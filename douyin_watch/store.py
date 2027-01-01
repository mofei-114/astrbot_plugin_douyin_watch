"""Async SQLite persistence (WAL mode) for watch state, dedup, budgets, and circuit breakers."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite

from .models import VALID_VIDEO_STATES, VideoDigest, WatchConfig

RETRY_BACKOFF_SECONDS: tuple[int, ...] = (3_600, 21_600, 86_400)  # 1h, 6h, 24h
MAX_RETRY_ATTEMPTS: int = 3

_NORM_SPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class BudgetStatus:
    """Result of checking daily soft/hard usage caps."""

    allowed: bool
    soft_exceeded: bool
    hard_exceeded: bool
    reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)


def make_content_hash(author: str, desc: str) -> str:
    """Compute a stable Layer-2 dedup hash from author and normalized description."""
    norm_author = _NORM_SPACE_RE.sub(" ", (author or "").strip().lower())
    norm_desc = _NORM_SPACE_RE.sub(" ", (desc or "").strip().lower())
    if not norm_author and not norm_desc:
        return ""
    payload = f"{norm_author}\x1f{norm_desc}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _local_tzinfo(tz_name: str | None = "Asia/Shanghai") -> Any:
    """Resolve the usage-day timezone with a zero-tzdata UTC+8 fallback.

    Mirrors video_watch.store._local_tzinfo so both plugins bucket daily
    usage by the same local calendar day.
    """
    cleaned = str(tz_name or "Asia/Shanghai").strip() or "Asia/Shanghai"
    try:
        return ZoneInfo(cleaned)
    except Exception:
        pass
    if cleaned != "Asia/Shanghai":
        try:
            return ZoneInfo("Asia/Shanghai")
        except Exception:
            pass
    return timezone(timedelta(hours=8))


def _default_date_str(tz_name: str | None = None) -> str:
    """Current calendar day in the configured timezone (default Asia/Shanghai).

    Daily usage counters reset at local midnight, not 08:00 Beijing time.
    """
    return datetime.now(_local_tzinfo(tz_name)).strftime("%Y-%m-%d")


class WatchStore:
    """Async SQLite store managing video state machine, caches, quotas, and circuit breakers."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: Callable[[], float] | None = None,
        date_fn: Callable[[], str] | None = None,
        tz_name: str | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._clock = clock or time.time
        self._date_fn = date_fn or (lambda: _default_date_str(tz_name))
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> WatchStore:
        await self.initialize()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def initialize(self) -> None:
        """Open SQLite connection, enable WAL mode, and ensure schema exists."""
        async with self._lock:
            if self._conn is not None:
                return
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(self.db_path)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            await conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    aweme_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL CHECK (state IN ('discovered','watched','shared','skipped','failed')),
                    media_type TEXT NOT NULL DEFAULT 'video',
                    source_channel TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL DEFAULT '',
                    author_id TEXT NOT NULL DEFAULT '',
                    desc TEXT NOT NULL DEFAULT '',
                    digest_json TEXT,
                    last_error TEXT NOT NULL DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    next_retry_at REAL,
                    shared_at REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_videos_state_retry
                    ON videos (state, next_retry_at);
                CREATE INDEX IF NOT EXISTS idx_videos_content_hash
                    ON videos (content_hash);
                CREATE INDEX IF NOT EXISTS idx_videos_updated_at
                    ON videos (updated_at DESC);

                CREATE TABLE IF NOT EXISTS daily_usage (
                    date TEXT PRIMARY KEY,
                    watches INTEGER NOT NULL DEFAULT 0,
                    shares INTEGER NOT NULL DEFAULT 0,
                    tokens_est INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS circuit_breaker (
                    key TEXT PRIMARY KEY,
                    reason TEXT NOT NULL DEFAULT '',
                    opened_at REAL NOT NULL,
                    cooldown_until REAL NOT NULL
                );
                """
            )
            await conn.commit()
            self._conn = conn

    async def close(self) -> None:
        """Close the SQLite connection cleanly."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("WatchStore is not initialized; call await store.initialize() first.")
        return self._conn

    # ------------------------------------------------------------------
    # Video State Machine
    # ------------------------------------------------------------------

    async def record_discovered(
        self,
        aweme_id: str,
        *,
        media_type: str = "video",
        source_channel: str = "",
        content_hash: str = "",
        author_id: str = "",
        desc: str = "",
    ) -> bool:
        """Insert a newly discovered video if not already tracked. Returns True if inserted."""
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute(
                """
                INSERT OR IGNORE INTO videos (
                    aweme_id, state, media_type, source_channel, content_hash,
                    author_id, desc, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, 'discovered', ?, ?, ?, ?, ?, NULL, '', 0, NULL, NULL, ?, ?)
                """,
                (
                    aweme_id,
                    "note" if media_type == "note" else "video",
                    source_channel,
                    content_hash,
                    author_id,
                    desc[:500],
                    now,
                    now,
                ),
            )
            await conn.commit()
            return cur.rowcount > 0

    async def mark_watched(
        self,
        aweme_id: str,
        digest: VideoDigest,
        *,
        content_hash: str = "",
        source_channel: str = "",
        author_id: str = "",
    ) -> None:
        """Persist a watched VideoDigest and move video into 'watched' state."""
        now = self._clock()
        digest_json = digest.to_json()
        effective_hash = content_hash or make_content_hash(
            digest.author_name, digest.title_or_desc
        )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO videos (
                    aweme_id, state, media_type, source_channel, content_hash,
                    author_id, desc, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, 'watched', ?, ?, ?, ?, ?, ?, '', 0, NULL, NULL, ?, ?)
                ON CONFLICT(aweme_id) DO UPDATE SET
                    state = CASE WHEN videos.state = 'shared' THEN 'shared' ELSE 'watched' END,
                    media_type = excluded.media_type,
                    source_channel = CASE WHEN excluded.source_channel != '' THEN excluded.source_channel ELSE videos.source_channel END,
                    content_hash = CASE WHEN excluded.content_hash != '' THEN excluded.content_hash ELSE videos.content_hash END,
                    author_id = CASE WHEN excluded.author_id != '' THEN excluded.author_id ELSE videos.author_id END,
                    desc = CASE WHEN excluded.desc != '' THEN excluded.desc ELSE videos.desc END,
                    digest_json = excluded.digest_json,
                    last_error = '',
                    next_retry_at = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    aweme_id,
                    digest.media_type,
                    source_channel,
                    effective_hash,
                    author_id,
                    digest.title_or_desc[:500],
                    digest_json,
                    now,
                    now,
                ),
            )
            await conn.commit()

    async def mark_shared(
        self,
        aweme_id: str,
        *,
        digest: VideoDigest | None = None,
        content_hash: str = "",
    ) -> None:
        """Transition a video to 'shared' and stamp shared_at."""
        now = self._clock()
        digest_json = digest.to_json() if digest is not None else None
        media_type = digest.media_type if digest is not None else "video"
        desc = digest.title_or_desc[:500] if digest is not None else ""
        effective_hash = content_hash or (
            make_content_hash(digest.author_name, digest.title_or_desc)
            if digest is not None
            else ""
        )
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO videos (
                    aweme_id, state, media_type, source_channel, content_hash,
                    author_id, desc, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, 'shared', ?, '', ?, '', ?, ?, '', 0, NULL, ?, ?, ?)
                ON CONFLICT(aweme_id) DO UPDATE SET
                    state = 'shared',
                    digest_json = COALESCE(excluded.digest_json, videos.digest_json),
                    content_hash = CASE WHEN excluded.content_hash != '' THEN excluded.content_hash ELSE videos.content_hash END,
                    shared_at = excluded.shared_at,
                    next_retry_at = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    aweme_id,
                    media_type,
                    effective_hash,
                    desc,
                    digest_json,
                    now,
                    now,
                    now,
                ),
            )
            await conn.commit()

    async def mark_skipped(
        self,
        aweme_id: str,
        *,
        reason: str = "",
        media_type: str = "video",
        source_channel: str = "",
        content_hash: str = "",
        desc: str = "",
    ) -> None:
        """Mark a candidate video as intentionally skipped (e.g., failed triage or too long)."""
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO videos (
                    aweme_id, state, media_type, source_channel, content_hash,
                    author_id, desc, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, 'skipped', ?, ?, ?, '', ?, NULL, ?, 0, NULL, NULL, ?, ?)
                ON CONFLICT(aweme_id) DO UPDATE SET
                    state = 'skipped',
                    last_error = excluded.last_error,
                    next_retry_at = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    aweme_id,
                    "note" if media_type == "note" else "video",
                    source_channel,
                    content_hash,
                    desc[:500],
                    reason[:500],
                    now,
                    now,
                ),
            )
            await conn.commit()

    async def mark_failed(
        self,
        aweme_id: str,
        *,
        error: str = "",
        max_attempts: int = MAX_RETRY_ATTEMPTS,
        media_type: str = "video",
        source_channel: str = "",
    ) -> tuple[int, float | None, bool]:
        """Record a failed attempt with tiered backoff (1h / 6h / 24h, max 3).

        Returns:
            (attempts, next_retry_at, exhausted)
        """
        now = self._clock()
        async with self._lock:
            conn = self._require_conn()
            cur = await conn.execute(
                "SELECT attempts FROM videos WHERE aweme_id = ?",
                (aweme_id,),
            )
            row = await cur.fetchone()
            prev_attempts = int(row["attempts"]) if row is not None else 0
            attempts = prev_attempts + 1

            exhausted = attempts >= max_attempts
            if exhausted:
                next_retry_at: float | None = None
            else:
                backoff_idx = min(attempts - 1, len(RETRY_BACKOFF_SECONDS) - 1)
                next_retry_at = now + RETRY_BACKOFF_SECONDS[backoff_idx]

            await conn.execute(
                """
                INSERT INTO videos (
                    aweme_id, state, media_type, source_channel, content_hash,
                    author_id, desc, digest_json, last_error, attempts,
                    next_retry_at, shared_at, created_at, updated_at
                ) VALUES (?, 'failed', ?, ?, '', '', '', NULL, ?, ?, ?, NULL, ?, ?)
                ON CONFLICT(aweme_id) DO UPDATE SET
                    state = 'failed',
                    last_error = excluded.last_error,
                    attempts = excluded.attempts,
                    next_retry_at = excluded.next_retry_at,
                    updated_at = excluded.updated_at
                """,
                (
                    aweme_id,
                    "note" if media_type == "note" else "video",
                    source_channel,
                    error[:500],
                    attempts,
                    next_retry_at,
                    now,
                    now,
                ),
            )
            await conn.commit()
            return attempts, next_retry_at, exhausted

    async def get_video(self, aweme_id: str) -> dict[str, Any] | None:
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT * FROM videos WHERE aweme_id = ?",
            (aweme_id,),
        )
        row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def list_videos(
        self,
        *,
        state: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        conn = self._require_conn()
        if state is not None:
            if state not in VALID_VIDEO_STATES:
                raise ValueError(f"Invalid video state: {state!r}")
            cur = await conn.execute(
                "SELECT * FROM videos WHERE state = ? ORDER BY updated_at DESC LIMIT ?",
                (state, max(1, int(limit))),
            )
        else:
            cur = await conn.execute(
                "SELECT * FROM videos ORDER BY updated_at DESC LIMIT ?",
                (max(1, int(limit))),
            )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def list_retryable_videos(
        self,
        *,
        limit: int = 20,
        max_attempts: int = MAX_RETRY_ATTEMPTS,
    ) -> list[dict[str, Any]]:
        """Return failed videos whose retry backoff window has elapsed and attempts < max."""
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT * FROM videos
            WHERE state = 'failed'
              AND attempts < ?
              AND next_retry_at IS NOT NULL
              AND next_retry_at <= ?
            ORDER BY next_retry_at ASC
            LIMIT ?
            """,
            (max_attempts, now, max(1, int(limit))),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 3-Layer Deduplication & Digest Cache
    # ------------------------------------------------------------------

    async def is_duplicate(
        self,
        aweme_id: str,
        *,
        content_hash: str = "",
        blocked_states: tuple[str, ...] = ("watched", "shared", "skipped"),
        respect_failed_backoff: bool = True,
        max_attempts: int = MAX_RETRY_ATTEMPTS,
        share_cooldown_seconds: float | None = None,
    ) -> tuple[bool, str]:
        """3-layer dedup check.

        Layer 1: Exact `aweme_id` state match (or failed under backoff / exhausted).
        Layer 2: Same `content_hash` already watched/shared (catches reposts / duplicate uploads).
        Layer 3: Recent share recency window (`shared_at` within `share_cooldown_seconds`).

        Returns:
            (is_dup, reason)
        """
        now = self._clock()
        conn = self._require_conn()

        # Layer 1: Exact aweme_id check
        cur = await conn.execute(
            "SELECT state, attempts, next_retry_at, shared_at FROM videos WHERE aweme_id = ?",
            (aweme_id,),
        )
        row = await cur.fetchone()
        if row is not None:
            state = str(row["state"])
            if state in blocked_states:
                return True, f"layer1_aweme_id:{state}"
            if state == "failed" and respect_failed_backoff:
                attempts = int(row["attempts"])
                next_retry_at = row["next_retry_at"]
                if attempts >= max_attempts:
                    return True, "layer1_failed_exhausted"
                if next_retry_at is not None and float(next_retry_at) > now:
                    return True, "layer1_failed_backoff"
            # Layer 3: Explicit share cooldown even if 'shared' wasn't in blocked_states
            if share_cooldown_seconds is not None and row["shared_at"] is not None:
                if now - float(row["shared_at"]) < share_cooldown_seconds:
                    return True, "layer3_recently_shared"

        # Layer 2: Normalized content_hash match across watched/shared items
        if content_hash:
            cur2 = await conn.execute(
                """
                SELECT aweme_id, state, shared_at FROM videos
                WHERE content_hash = ?
                  AND aweme_id != ?
                  AND state IN ('watched', 'shared')
                LIMIT 1
                """,
                (content_hash, aweme_id),
            )
            dup_row = await cur2.fetchone()
            if dup_row is not None:
                return True, f"layer2_content_hash:{dup_row['aweme_id']}"

        return False, ""

    async def get_cached_digest(
        self,
        aweme_id: str,
        *,
        ttl_seconds: int = 86_400,
    ) -> VideoDigest | None:
        """Return a cached VideoDigest if present and newer than ttl_seconds."""
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT digest_json, updated_at FROM videos WHERE aweme_id = ?",
            (aweme_id,),
        )
        row = await cur.fetchone()
        if row is None or not row["digest_json"]:
            return None
        updated_at = float(row["updated_at"])
        if ttl_seconds > 0 and (now - updated_at) > ttl_seconds:
            return None
        try:
            return VideoDigest.from_json(str(row["digest_json"]))
        except (ValueError, TypeError):
            return None

    # ------------------------------------------------------------------
    # Daily Usage & Soft/Hard Caps
    # ------------------------------------------------------------------

    async def increment_usage(
        self,
        *,
        watches: int = 0,
        shares: int = 0,
        tokens_est: int = 0,
        date_str: str | None = None,
    ) -> dict[str, int]:
        """Atomically increment daily counters and return updated totals."""
        day = date_str or self._date_fn()
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO daily_usage (date, watches, shares, tokens_est)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    watches = daily_usage.watches + excluded.watches,
                    shares = daily_usage.shares + excluded.shares,
                    tokens_est = daily_usage.tokens_est + excluded.tokens_est
                """,
                (day, max(0, int(watches)), max(0, int(shares)), max(0, int(tokens_est))),
            )
            await conn.commit()
            cur = await conn.execute(
                "SELECT watches, shares, tokens_est FROM daily_usage WHERE date = ?",
                (day,),
            )
            row = await cur.fetchone()
            return {
                "watches": int(row["watches"]) if row else 0,
                "shares": int(row["shares"]) if row else 0,
                "tokens_est": int(row["tokens_est"]) if row else 0,
            }

    async def get_daily_usage(self, date_str: str | None = None) -> dict[str, int]:
        day = date_str or self._date_fn()
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT watches, shares, tokens_est FROM daily_usage WHERE date = ?",
            (day,),
        )
        row = await cur.fetchone()
        if row is None:
            return {"watches": 0, "shares": 0, "tokens_est": 0}
        return {
            "watches": int(row["watches"]),
            "shares": int(row["shares"]),
            "tokens_est": int(row["tokens_est"]),
        }

    async def check_daily_budget(
        self,
        config: WatchConfig,
        *,
        for_share: bool = False,
        date_str: str | None = None,
    ) -> BudgetStatus:
        """Check whether today's usage is within soft and hard caps."""
        usage = await self.get_daily_usage(date_str=date_str)
        watches = usage["watches"]
        shares = usage["shares"]
        tokens = usage["tokens_est"]

        soft_reasons: list[str] = []
        hard_reasons: list[str] = []

        if config.daily_watch_hard_cap > 0 and watches >= config.daily_watch_hard_cap:
            hard_reasons.append(
                f"watches_hard_cap({watches}/{config.daily_watch_hard_cap})"
            )
        elif config.daily_watch_soft_cap > 0 and watches >= config.daily_watch_soft_cap:
            soft_reasons.append(
                f"watches_soft_cap({watches}/{config.daily_watch_soft_cap})"
            )

        if config.daily_token_hard_cap > 0 and tokens >= config.daily_token_hard_cap:
            hard_reasons.append(
                f"tokens_hard_cap({tokens}/{config.daily_token_hard_cap})"
            )
        elif config.daily_token_soft_cap > 0 and tokens >= config.daily_token_soft_cap:
            soft_reasons.append(
                f"tokens_soft_cap({tokens}/{config.daily_token_soft_cap})"
            )

        if for_share and (
            config.daily_share_cap <= 0 or shares >= config.daily_share_cap
        ):
            hard_reasons.append(
                f"shares_cap({shares}/{max(0, config.daily_share_cap)})"
            )

        hard_exceeded = bool(hard_reasons)
        soft_exceeded = bool(soft_reasons) or hard_exceeded
        reason = "; ".join(hard_reasons or soft_reasons)
        return BudgetStatus(
            allowed=not hard_exceeded,
            soft_exceeded=soft_exceeded,
            hard_exceeded=hard_exceeded,
            reason=reason,
            usage=usage,
        )

    # ------------------------------------------------------------------
    # Circuit Breaker
    # ------------------------------------------------------------------

    async def open_circuit(
        self,
        key: str,
        reason: str,
        *,
        cooldown_seconds: int = 3_600,
    ) -> float:
        """Trip a named circuit breaker until now + cooldown_seconds. Returns cooldown_until."""
        now = self._clock()
        cooldown_until = now + max(1, int(cooldown_seconds))
        async with self._lock:
            conn = self._require_conn()
            await conn.execute(
                """
                INSERT INTO circuit_breaker (key, reason, opened_at, cooldown_until)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    reason = excluded.reason,
                    opened_at = excluded.opened_at,
                    cooldown_until = excluded.cooldown_until
                """,
                (key, reason[:500], now, cooldown_until),
            )
            await conn.commit()
        return cooldown_until

    async def is_circuit_open(self, key: str) -> tuple[bool, str, float]:
        """Check whether a circuit breaker is currently tripped.

        Returns:
            (is_open, reason, remaining_seconds)
        """
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            "SELECT reason, cooldown_until FROM circuit_breaker WHERE key = ?",
            (key,),
        )
        row = await cur.fetchone()
        if row is None:
            return False, "", 0.0
        cooldown_until = float(row["cooldown_until"])
        remaining = cooldown_until - now
        if remaining > 0:
            return True, str(row["reason"]), remaining
        return False, "", 0.0

    async def reset_circuit(self, key: str) -> None:
        """Clear a circuit breaker entry."""
        async with self._lock:
            conn = self._require_conn()
            await conn.execute("DELETE FROM circuit_breaker WHERE key = ?", (key,))
            await conn.commit()

    async def list_open_circuits(self) -> list[dict[str, Any]]:
        """List all currently active (non-expired) circuit breakers."""
        now = self._clock()
        conn = self._require_conn()
        cur = await conn.execute(
            """
            SELECT key, reason, opened_at, cooldown_until
            FROM circuit_breaker
            WHERE cooldown_until > ?
            ORDER BY cooldown_until ASC
            """,
            (now,),
        )
        rows = await cur.fetchall()
        return [dict(r) for r in rows]
