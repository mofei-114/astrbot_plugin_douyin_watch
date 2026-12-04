"""Unit tests for douyin_watch.store (real SQLite WAL database)."""

from __future__ import annotations

from pathlib import Path

import aiosqlite
import pytest

from douyin_watch.models import VideoDigest, WatchConfig
from douyin_watch.store import (
    RETRY_BACKOFF_SECONDS,
    WatchStore,
    make_content_hash,
)


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_store_wal_mode_and_state_machine(tmp_path: Path) -> None:
    db_file = tmp_path / "watch.sqlite3"
    clock = _FakeClock()

    async with WatchStore(db_file, clock=clock, date_fn=lambda: "2026-12-04") as store:
        # Verify WAL mode is active on disk SQLite.
        async with aiosqlite.connect(str(db_file)) as check_conn:
            cur = await check_conn.execute("PRAGMA journal_mode;")
            row = await cur.fetchone()
            assert row is not None and str(row[0]).lower() == "wal"

        inserted = await store.record_discovered(
            "7660875690212492466",
            media_type="video",
            source_channel="feed",
            content_hash=make_content_hash("小猫博主", "橘猫打呼噜"),
            desc="橘猫打呼噜",
        )
        assert inserted is True
        # Second discover is a no-op.
        assert await store.record_discovered("7660875690212492466") is False

        digest = VideoDigest(
            aweme_id="7660875690212492466",
            media_type="video",
            title_or_desc="橘猫打呼噜",
            author_name="小猫博主",
            summary="一只橘猫在沙发上发出很大的呼噜声。",
            visual_highlights=["[画面] 橘猫蜷在沙发上"],
            confidence="high",
            mode_used="keyframes_only",
        )
        await store.mark_watched("7660875690212492466", digest)
        row_data = await store.get_video("7660875690212492466")
        assert row_data is not None
        assert row_data["state"] == "watched"

        cached = await store.get_cached_digest("7660875690212492466", ttl_seconds=86_400)
        assert cached is not None
        assert cached.summary == digest.summary

        # Advance beyond 24h TTL -> cache miss.
        clock.advance(86_401)
        assert (
            await store.get_cached_digest("7660875690212492466", ttl_seconds=86_400)
            is None
        )

        # Mark shared transitions state and records shared_at.
        await store.mark_shared("7660875690212492466")
        shared_row = await store.get_video("7660875690212492466")
        assert shared_row is not None
        assert shared_row["state"] == "shared"
        assert shared_row["shared_at"] == clock.now

        # Skipped state works.
        await store.mark_skipped("6914948781100338440", reason="too_long")
        skipped_row = await store.get_video("6914948781100338440")
        assert skipped_row is not None
        assert skipped_row["state"] == "skipped"


@pytest.mark.asyncio
async def test_tiered_retry_backoff_and_exhaustion(tmp_path: Path) -> None:
    clock = _FakeClock(10_000.0)
    async with WatchStore(tmp_path / "retry.sqlite3", clock=clock) as store:
        aweme_id = "6918273131559881997"

        # Attempt 1 -> 1h backoff
        attempts, next_at, exhausted = await store.mark_failed(aweme_id, error="timeout1")
        assert attempts == 1
        assert exhausted is False
        assert next_at == 10_000.0 + RETRY_BACKOFF_SECONDS[0]
        assert await store.list_retryable_videos() == []

        # Layer-1 dedup blocks during backoff window.
        dup, reason = await store.is_duplicate(aweme_id)
        assert dup is True and reason == "layer1_failed_backoff"

        # Advance 1h -> becomes retryable.
        clock.advance(RETRY_BACKOFF_SECONDS[0] + 1)
        retryable = await store.list_retryable_videos()
        assert len(retryable) == 1 and retryable[0]["aweme_id"] == aweme_id
        dup2, _ = await store.is_duplicate(aweme_id)
        assert dup2 is False

        # Attempt 2 -> 6h backoff
        attempts, next_at, exhausted = await store.mark_failed(aweme_id, error="timeout2")
        assert attempts == 2
        assert exhausted is False
        assert next_at == clock.now + RETRY_BACKOFF_SECONDS[1]

        # Attempt 3 -> exhausted permanently (max 3)
        clock.advance(RETRY_BACKOFF_SECONDS[1] + 1)
        attempts, next_at, exhausted = await store.mark_failed(aweme_id, error="timeout3")
        assert attempts == 3
        assert exhausted is True
        assert next_at is None
        assert await store.list_retryable_videos() == []
        dup3, reason3 = await store.is_duplicate(aweme_id)
        assert dup3 is True and reason3 == "layer1_failed_exhausted"


@pytest.mark.asyncio
async def test_three_layer_dedup(tmp_path: Path) -> None:
    clock = _FakeClock(50_000.0)
    async with WatchStore(tmp_path / "dedup.sqlite3", clock=clock) as store:
        chash = make_content_hash("旅行日记", "成都大熊猫基地实拍")
        digest = VideoDigest(
            aweme_id="7660875690212492466",
            author_name="旅行日记",
            title_or_desc="成都大熊猫基地实拍",
            summary="大熊猫吃竹子",
        )
        await store.mark_shared("7660875690212492466", digest=digest, content_hash=chash)

        # Layer 1: exact aweme_id
        is_dup, reason = await store.is_duplicate("7660875690212492466")
        assert is_dup is True and reason == "layer1_aweme_id:shared"

        # Layer 2: different aweme_id, identical content hash
        is_dup2, reason2 = await store.is_duplicate(
            "7660875690212499999", content_hash=chash
        )
        assert is_dup2 is True and reason2.startswith("layer2_content_hash:")

        # Layer 3: share recency window when 'shared' isn't in blocked_states
        is_dup3, reason3 = await store.is_duplicate(
            "7660875690212492466",
            blocked_states=(),
            share_cooldown_seconds=3600.0,
        )
        assert is_dup3 is True and reason3 == "layer3_recently_shared"


@pytest.mark.asyncio
async def test_daily_caps_and_circuit_breaker(tmp_path: Path) -> None:
    clock = _FakeClock(200_000.0)
    cfg = WatchConfig(
        daily_watch_soft_cap=2,
        daily_watch_hard_cap=3,
        daily_share_cap=1,
        daily_token_soft_cap=5000,
        daily_token_hard_cap=10_000,
    )
    async with WatchStore(
        tmp_path / "caps.sqlite3", clock=clock, date_fn=lambda: "2026-12-04"
    ) as store:
        b0 = await store.check_daily_budget(cfg)
        assert b0.allowed is True and b0.soft_exceeded is False

        await store.increment_usage(watches=2, tokens_est=3000)
        b1 = await store.check_daily_budget(cfg)
        assert b1.allowed is True and b1.soft_exceeded is True and b1.hard_exceeded is False

        await store.increment_usage(watches=1, shares=1, tokens_est=2000)
        b2 = await store.check_daily_budget(cfg)
        assert b2.allowed is False and b2.hard_exceeded is True

        # Share cap check (positive cap reached + zero cap explicitly blocks all shares)
        b_share = await store.check_daily_budget(
            WatchConfig(daily_watch_hard_cap=10, daily_share_cap=1),
            for_share=True,
        )
        assert b_share.allowed is False and "shares_cap" in b_share.reason

        b_zero_share = await store.check_daily_budget(
            WatchConfig(daily_watch_hard_cap=10, daily_share_cap=0),
            for_share=True,
            date_str="2026-12-05",
        )
        assert b_zero_share.allowed is False
        assert b_zero_share.hard_exceeded is True
        assert "shares_cap(0/0)" in b_zero_share.reason

        # Circuit breaker open -> active -> expires -> reset
        await store.open_circuit("douyin_browser", "captcha_detected", cooldown_seconds=600)
        is_open, reason, rem = await store.is_circuit_open("douyin_browser")
        assert is_open is True and reason == "captcha_detected" and rem == pytest.approx(600.0)
        assert len(await store.list_open_circuits()) == 1

        clock.advance(601)
        is_open2, _, rem2 = await store.is_circuit_open("douyin_browser")
        assert is_open2 is False and rem2 == 0.0

        await store.open_circuit("douyin_http", "rate_limit", cooldown_seconds=1200)
        await store.reset_circuit("douyin_http")
        assert (await store.is_circuit_open("douyin_http"))[0] is False


def test_watch_config_supports_nested_schema_sections() -> None:
    cfg = WatchConfig.from_mapping(
        {
            "reactive": {"cache_ttl_hours": 12},
            "extract": {
                "max_video_bytes_mb": 20,
                "analysis_depth": "lean",
                "frames_target": 6,
                "frame_max_edge": 640,
                "comments_count": 6,
            },
            "understanding": {
                "vision_provider_id": "gemini/gemini-4-hydrogen",
                "try_native_video": False,
                "try_native_audio": False,
                "max_output_tokens": 4096,
            },
            "browser": {"enable_browser_fallback": True, "headless": False, "idle_close_seconds": 120},
            "proactive": {"daily_share_limit": 0, "daily_watch_limit": 15},
            "policy": {"captcha_cooldown_minutes": 120},
        }
    )
    assert cfg.digest_cache_ttl_s == 43_200
    assert cfg.max_download_bytes == 20_000_000
    assert cfg.analysis_depth == "lean"
    assert cfg.frames_target == 6
    assert cfg.frame_max_edge == 640
    assert cfg.comment_count == 6
    assert cfg.provider_id == "gemini/gemini-4-hydrogen"
    assert cfg.enable_native_video is False
    assert cfg.enable_native_audio is False
    assert cfg.max_output_tokens == 4096
    assert cfg.browser_idle_close_s == 120.0
    assert cfg.daily_share_cap == 0
    assert cfg.daily_watch_hard_cap == 15
    assert cfg.circuit_breaker_cooldown_s == 7200
