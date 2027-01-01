"""Autonomous Douyin browsing, Stage 0 triage, and Option B cross-channel proactive share matrix."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..dm.client import DouyinDmClient
from ..media import async_media_workdir
from ..models import (
    BrowseCandidate,
    DouyinMedia,
    HotTopic,
    VideoDigest,
    WatchConfig,
)
from ..store import WatchStore, make_content_hash
from ..transport import (
    BrowserUnavailableError,
    BrowserXhrTransport,
    CaptchaError,
    DouyinTransportError,
    HttpFastTransport,
    LoginWallError,
    MediaTooLargeError,
)
from ..url_parser import extract_douyin_refs_from_text, is_valid_aweme_id
from .bridge import CompanionBridge, ShareOutcome, ShareTargetOutcome, redact_identifier
from .reactive import (
    CIRCUIT_BROWSER_CAPTCHA,
    CIRCUIT_BROWSER_LOGIN_WALL,
    DouyinWatchService,
)

logger = logging.getLogger("astrbot_plugin_douyin_watch.companion.proactive")

QqShareMode = Literal["off", "message_only", "video_only", "video_and_message"]
DouyinShareMode = Literal["off", "card_only", "message_only", "card_and_message"]
ChannelOverride = Literal["all", "qq", "douyin"]

VALID_QQ_SHARE_MODES: frozenset[str] = frozenset(
    {"off", "message_only", "video_only", "video_and_message"}
)
VALID_DOUYIN_SHARE_MODES: frozenset[str] = frozenset(
    {"off", "card_only", "message_only", "card_and_message"}
)

_AD_SPAM_MARKERS: tuple[str, ...] = (
    "商品橱窗",
    "点击左下角小黄车",
    "同款链接在下方",
    "限时特惠秒杀",
    "#广告",
    "#推广",
)


@dataclass(slots=True)
class ProactiveConfig:
    """Configuration for autonomous background browsing and Option B cross-channel sharing."""

    auto_browse_enabled: bool = False
    interval_minutes: int = 180
    jitter_minutes: int = 25
    browse_sources: list[str] = field(default_factory=lambda: ["hot_search", "feed"])
    interests: list[str] = field(default_factory=list)
    max_candidates_per_run: int = 5
    daily_share_limit: int = 2
    daily_watch_limit: int = 20
    dry_run: bool = False
    min_gap_seconds: int = 30
    captcha_cooldown_s: int = 7200
    login_wall_cooldown_s: int = 3600

    # Option B Flexible Cross-Channel Share Matrix
    qq_share_mode: QqShareMode = "message_only"
    qq_video_max_mb: int = 40
    qq_message_include_url: bool = True
    douyin_share_mode: DouyinShareMode = "off"
    douyin_card_fallback_to_link: bool = True
    douyin_target_friend_name: str = ""
    douyin_target_user_id: str = ""
    cross_channel_context_hint: bool = True

    @classmethod
    def from_plugin_config(cls, config: Mapping[str, Any] | None) -> ProactiveConfig:
        cfg = config if isinstance(config, Mapping) else {}
        pro = cfg.get("proactive") if isinstance(cfg.get("proactive"), Mapping) else {}
        pol = cfg.get("policy") if isinstance(cfg.get("policy"), Mapping) else {}

        def _b(d: Mapping[str, Any], key: str, default: bool) -> bool:
            val = d.get(key, default)
            if isinstance(val, bool):
                return val
            return str(val).strip().lower() in ("1", "true", "yes", "on")

        def _i(d: Mapping[str, Any], key: str, default: int, lo: int = 0) -> int:
            try:
                return max(lo, int(d.get(key, default)))
            except (TypeError, ValueError):
                return default

        def _sl(d: Mapping[str, Any], key: str, default: list[str]) -> list[str]:
            raw = d.get(key)
            if isinstance(raw, (list, tuple)):
                return [str(x).strip() for x in raw if str(x).strip()]
            return list(default)

        sources = _sl(pro, "browse_sources", ["hot_search", "feed"])
        if not sources:
            sources = ["hot_search", "feed"]

        qq_mode = str(pro.get("qq_share_mode") or "message_only").strip().lower()
        if qq_mode not in VALID_QQ_SHARE_MODES:
            qq_mode = "message_only"

        dy_mode = str(pro.get("douyin_share_mode") or "off").strip().lower()
        if dy_mode not in VALID_DOUYIN_SHARE_MODES:
            dy_mode = "off"

        return cls(
            auto_browse_enabled=_b(pro, "auto_browse_enabled", False),
            interval_minutes=_i(pro, "interval_minutes", 180, lo=5),
            jitter_minutes=_i(pro, "jitter_minutes", 25, lo=0),
            browse_sources=sources,
            interests=_sl(pro, "interests", []),
            max_candidates_per_run=_i(pro, "max_candidates_per_run", 5, lo=1),
            daily_share_limit=_i(pro, "daily_share_limit", 2, lo=0),
            daily_watch_limit=_i(pro, "daily_watch_limit", 20, lo=1),
            dry_run=_b(pro, "dry_run", False),
            min_gap_seconds=_i(pol, "min_gap_seconds", 30, lo=0),
            captcha_cooldown_s=_i(pol, "captcha_cooldown_minutes", 120, lo=1) * 60,
            login_wall_cooldown_s=_i(pol, "login_wall_cooldown_minutes", 60, lo=1) * 60,
            qq_share_mode=qq_mode,  # type: ignore[arg-type]
            qq_video_max_mb=_i(pro, "qq_video_max_mb", 40, lo=1),
            qq_message_include_url=_b(pro, "qq_message_include_url", True),
            douyin_share_mode=dy_mode,  # type: ignore[arg-type]
            douyin_card_fallback_to_link=_b(pro, "douyin_card_fallback_to_link", True),
            douyin_target_friend_name=str(pro.get("douyin_target_friend_name") or "").strip(),
            douyin_target_user_id=str(pro.get("douyin_target_user_id") or "").strip(),
            cross_channel_context_hint=_b(pro, "cross_channel_context_hint", True),
        )


@dataclass(slots=True)
class BrowseRunResult:
    """Structured outcome of a manual or scheduled browse/share cycle."""

    status: str
    keyword: str = ""
    dry_run: bool = False
    hot_topics: list[HotTopic] = field(default_factory=list)
    candidates_discovered: int = 0
    candidates_after_triage: int = 0
    selected_candidate: BrowseCandidate | None = None
    digest: VideoDigest | None = None
    share_outcome: ShareOutcome | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "keyword": self.keyword,
            "dry_run": self.dry_run,
            "hot_topics": [t.to_dict() for t in self.hot_topics[:10]],
            "candidates_discovered": self.candidates_discovered,
            "candidates_after_triage": self.candidates_after_triage,
            "selected_aweme_id": self.selected_candidate.aweme_id if self.selected_candidate else "",
            "digest": self.digest.to_dict() if self.digest else None,
            "share_outcome": self.share_outcome.to_dict() if self.share_outcome else None,
            "notes": list(self.notes),
        }

    def format_summary(self) -> str:
        lines: list[str] = [f"【抖音刷片结果】状态：{self.status}"]
        if self.keyword:
            lines.append(f"关键词：{self.keyword}")
        if self.dry_run:
            lines.append("模式：演练（dry_run，不触发主动推送）")
        lines.append(
            f"候选发现：{self.candidates_discovered} 条 → 初筛去重后：{self.candidates_after_triage} 条"
        )
        if self.hot_topics:
            top_words = " / ".join(t.word for t in self.hot_topics[:5])
            lines.append(f"热榜参考：{top_words}")
        if self.digest is not None:
            lines.append("")
            lines.append(self.digest.to_prompt_block(max_chars=900))
            if self.digest.share_url:
                lines.append(f"链接：{self.digest.share_url}")
        if self.share_outcome is not None:
            so = self.share_outcome
            lines.append(
                f"\n主动分享：channel={so.channel}, accepted={so.accepted}, "
                f"delivered={so.delivered_count}, skipped={so.skipped_count}, "
                f"failed={so.failed_count}, reason={so.reason}"
            )
            for sub in so.outcomes:
                lines.append(
                    f"  - [{sub.channel}] target={sub.target_redacted or '-'} "
                    f"accepted={sub.accepted} skipped={sub.skipped} reason={sub.reason}"
                )
        if self.notes:
            lines.append("备注：" + "；".join(self.notes[:5]))
        return "\n".join(lines).strip()


def score_browse_candidate(
    candidate: BrowseCandidate,
    *,
    interests: list[str],
    max_duration_s: float = 300.0,
) -> tuple[bool, float, str]:
    """Stage 0 metadata triage: filter spam/oversize items and assign a relevance score."""
    if not candidate.aweme_id:
        return False, 0.0, "missing_aweme_id"
    if candidate.media_type == "video" and candidate.duration_s > max_duration_s > 0:
        return False, 0.0, f"duration_exceeded({candidate.duration_s:.0f}s)"

    haystack = " ".join(
        [
            candidate.desc or "",
            candidate.author_name or "",
            " ".join(candidate.tags or ()),
        ]
    ).lower()

    for marker in _AD_SPAM_MARKERS:
        if marker.lower() in haystack:
            return False, 0.0, f"ad_spam_marker({marker})"

    score = 0.0

    matched_interests = 0
    for kw in interests:
        cleaned = kw.strip().lower()
        if cleaned and cleaned in haystack:
            matched_interests += 1
            score += 3.0

    diggs = max(0, int(candidate.stats.digg_count))
    comments = max(0, int(candidate.stats.comment_count))
    score += math.log10(diggs + 1) * 0.6 + math.log10(comments + 1) * 0.4

    if candidate.media_type == "note":
        score += 1.0
    elif 8.0 <= candidate.duration_s <= 95.0:
        score += 1.5
    elif 0 < candidate.duration_s <= 180.0:
        score += 0.6

    if len((candidate.desc or "").strip()) >= 8:
        score += 0.5

    if candidate.keyword:
        score += 0.8

    reason = f"interests={matched_interests}" if matched_interests else "engagement"
    return True, round(score, 3), reason


class ProactiveBrowseOrchestrator:
    """Schedules and executes autonomous Douyin browsing + cross-channel (QQ × Douyin) sharing."""

    def __init__(
        self,
        *,
        http_transport: HttpFastTransport,
        browser_transport: BrowserXhrTransport | None,
        watch_service: DouyinWatchService,
        bridge: CompanionBridge,
        store: WatchStore,
        watch_config: WatchConfig,
        proactive_config: ProactiveConfig,
        dm_client: DouyinDmClient | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.http_transport = http_transport
        self.browser_transport = browser_transport
        self.watch_service = watch_service
        self.bridge = bridge
        self.store = store
        self.watch_config = watch_config
        self.proactive_config = proactive_config
        self.dm_client = dm_client
        self._clock = clock or time.monotonic

        self._run_lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._last_run_mono: float = 0.0
        self._last_status: str = "idle"
        self._interest_cursor: int = 0

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        """Start the background autonomous browse loop if not already running."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._background_loop(), name="douyin_watch_proactive")
        logger.info(
            "Started Douyin proactive browse loop (interval=%dm ±%dm, qq=%s, douyin=%s, dry_run=%s)",
            self.proactive_config.interval_minutes,
            self.proactive_config.jitter_minutes,
            self.proactive_config.qq_share_mode,
            self.proactive_config.douyin_share_mode,
            self.proactive_config.dry_run,
        )

    async def stop(self) -> None:
        """Stop and await the background browse task cleanly (zero zombie tasks)."""
        self._stop_event.set()
        task = self._task
        self._task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.debug("Proactive browse task exited with error on stop: %s", exc)

    def _compute_next_delay_seconds(self) -> float:
        base_m = float(self.proactive_config.interval_minutes)
        jitter_m = float(self.proactive_config.jitter_minutes)
        effective_m = base_m + (random.uniform(-jitter_m, jitter_m) if jitter_m > 0 else 0.0)
        return max(60.0, effective_m * 60.0)

    async def _background_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                delay = self._compute_next_delay_seconds()
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    break
                except asyncio.TimeoutError:
                    pass
                if self._stop_event.is_set():
                    break
                try:
                    result = await self.run_once(respect_min_gap=True)
                    logger.info(
                        "Scheduled Douyin browse finished: status=%s discovered=%d triaged=%d",
                        result.status,
                        result.candidates_discovered,
                        result.candidates_after_triage,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Scheduled Douyin proactive browse cycle failed unexpectedly")
        except asyncio.CancelledError:
            raise

    async def _browser_circuit_status(self) -> tuple[bool, str]:
        for key in (CIRCUIT_BROWSER_CAPTCHA, CIRCUIT_BROWSER_LOGIN_WALL):
            is_open, reason, remaining = await self.store.is_circuit_open(key)
            if is_open:
                return True, f"{key}冷却中（剩余 {int(remaining // 60)} 分钟：{reason}）"
        return False, ""

    def _resolve_douyin_friend_name(self) -> str:
        if self.proactive_config.douyin_target_friend_name:
            return self.proactive_config.douyin_target_friend_name
        if self.watch_config.dm_share_friend_name:
            return self.watch_config.dm_share_friend_name
        if self.watch_config.dm_watched_conversations:
            return self.watch_config.dm_watched_conversations[0]
        return ""

    async def deliver_cross_channel_share(
        self,
        digest: VideoDigest,
        *,
        media: DouyinMedia | None = None,
        reason: str = "",
        channel_override: ChannelOverride = "all",
        administrator_test: bool = False,
    ) -> ShareOutcome:
        """Execute Option B flexible (QQ × Douyin DM) share routing from one cached VideoDigest."""
        eff_channel = (channel_override or "all").strip().lower()
        if eff_channel not in ("all", "qq", "douyin"):
            eff_channel = "all"

        want_douyin = eff_channel in ("all", "douyin") and self.proactive_config.douyin_share_mode != "off"
        want_qq = eff_channel in ("all", "qq") and self.proactive_config.qq_share_mode != "off"

        if not want_douyin and not want_qq:
            return ShareOutcome(
                accepted=False,
                channel="none",
                reason="all_share_channels_off",
            )

        canonical_url = digest.share_url or (
            f"https://www.douyin.com/{'note' if digest.media_type == 'note' else 'video'}/{digest.aweme_id}"
        )

        combined_outcomes: list[ShareTargetOutcome] = []
        total_delivered = 0
        total_skipped = 0
        total_failed = 0
        active_channels: list[str] = []

        def _tally(
            outcome: ShareTargetOutcome | None = None,
            *,
            outcomes: list[ShareTargetOutcome] | None = None,
            delivered: int = 0,
            skipped: int = 0,
            failed: int = 0,
        ) -> None:
            """单一记账口：计数与 outcomes 列表永远成对写入。

            任何渠道分支都只走这里，不要再手写 total_* += 或 combined_outcomes.append。
            """
            nonlocal total_delivered, total_skipped, total_failed
            total_delivered += delivered
            total_skipped += skipped
            total_failed += failed
            if outcomes:
                combined_outcomes.extend(outcomes)
            if outcome is not None:
                combined_outcomes.append(outcome)

        # ------------------------------------------------------------------
        # Step 1: Douyin DM Channel (executed first so QQ knows if card was sent)
        # ------------------------------------------------------------------
        douyin_card_sent = False
        if want_douyin:
            active_channels.append("douyin")
            dy_mode = self.proactive_config.douyin_share_mode
            friend_name = self._resolve_douyin_friend_name()
            douyin_targets_override = (
                [self.proactive_config.douyin_target_user_id]
                if self.proactive_config.douyin_target_user_id
                else None
            )

            # 1a. Native video card hover-share (for card_only & card_and_message)
            if dy_mode in ("card_only", "card_and_message"):
                card_ok = False
                card_error = ""
                fallback_recommended = True
                browser_blocked, block_note = await self._browser_circuit_status()

                if browser_blocked:
                    card_error = f"circuit_open:{block_note}"
                    fallback_recommended = False
                    _tally(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(friend_name) or "douyin_friend",
                            channel="douyin_card",
                            accepted=False,
                            skipped=True,
                            reason=card_error,
                        ),
                        skipped=1,
                    )
                elif self.dm_client is None or not friend_name:
                    card_error = "dm_client_or_friend_unconfigured"
                    _tally(
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(friend_name) or "douyin_friend",
                            channel="douyin_card",
                            accepted=False,
                            reason=card_error,
                        ),
                        failed=1,
                    )
                else:
                    try:
                        card_res = await self.dm_client.share_video_card(digest.aweme_id, friend_name)
                        card_ok = bool(card_res.ok)
                        card_error = str(card_res.error or "")
                        fallback_recommended = bool(card_res.fallback_recommended)
                        if card_ok:
                            douyin_card_sent = True
                            _tally(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(friend_name),
                                    channel="douyin_card",
                                    accepted=True,
                                    reason="native_card_sent",
                                ),
                                delivered=1,
                            )
                        else:
                            _tally(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(friend_name),
                                    channel="douyin_card",
                                    accepted=False,
                                    reason=card_error or "card_share_failed",
                                ),
                                failed=1,
                            )
                    except CaptchaError as exc:
                        await self.store.open_circuit(
                            CIRCUIT_BROWSER_CAPTCHA,
                            str(exc),
                            cooldown_seconds=self.proactive_config.captcha_cooldown_s,
                        )
                        fallback_recommended = False
                        _tally(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(friend_name),
                                channel="douyin_card",
                                accepted=False,
                                reason=f"captcha_tripped:{exc}",
                            ),
                            failed=1,
                        )
                    except LoginWallError as exc:
                        await self.store.open_circuit(
                            CIRCUIT_BROWSER_LOGIN_WALL,
                            str(exc),
                            cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
                        )
                        fallback_recommended = False
                        _tally(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(friend_name),
                                channel="douyin_card",
                                accepted=False,
                                reason=f"login_wall:{exc}",
                            ),
                            failed=1,
                        )
                    except Exception as exc:
                        card_error = f"card_exception:{type(exc).__name__}"
                        _tally(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(friend_name),
                                channel="douyin_card",
                                accepted=False,
                                reason=card_error,
                            ),
                            failed=1,
                        )

                # For strict card_only: fallback to plain link in /chat when configured & safe
                if (
                    dy_mode == "card_only"
                    and not card_ok
                    and fallback_recommended
                    and self.proactive_config.douyin_card_fallback_to_link
                    and self.dm_client is not None
                    and friend_name
                ):
                    try:
                        title_prefix = (digest.title_or_desc or "").strip()[:80]
                        link_msg = f"{title_prefix}\n{canonical_url}".strip()
                        sent_link = await self.dm_client.send_text(friend_name, link_msg)
                        if sent_link:
                            _tally(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(friend_name),
                                    channel="douyin_link_fallback",
                                    accepted=True,
                                    reason="card_fallback_link_sent",
                                ),
                                delivered=1,
                            )
                        else:
                            _tally(
                                ShareTargetOutcome(
                                    target_redacted=redact_identifier(friend_name) or "douyin_friend",
                                    channel="douyin_link_fallback",
                                    accepted=False,
                                    reason="card_fallback_link_rejected",
                                ),
                                failed=1,
                            )
                    except Exception as exc:
                        logger.warning("Douyin card_only link fallback failed: %s", exc)
                        _tally(
                            ShareTargetOutcome(
                                target_redacted=redact_identifier(friend_name) or "douyin_friend",
                                channel="douyin_link_fallback",
                                accepted=False,
                                reason=f"card_fallback_exception:{type(exc).__name__}",
                            ),
                            failed=1,
                        )

            # 1b. Douyin DM companion commentary (for message_only & card_and_message)
            if dy_mode in ("message_only", "card_and_message"):
                include_dy_url = True if dy_mode == "message_only" else (
                    not douyin_card_sent and self.proactive_config.douyin_card_fallback_to_link
                )
                dy_note = (
                    "我刚在抖音把这条视频卡片分享给了对方"
                    if (dy_mode == "card_and_message" and douyin_card_sent)
                    else ""
                )
                dy_msg_out = await self.bridge.submit_proactive_share(
                    digest,
                    reason=reason,
                    target_user_ids_override=douyin_targets_override,
                    platform_filter="douyin",
                    include_url=include_dy_url,
                    extra_context_note=dy_note,
                    administrator_test=administrator_test,
                )
                dy_outcomes = list(dy_msg_out.outcomes or [])
                if dy_outcomes:
                    for item in dy_outcomes:
                        item.channel = f"douyin:{item.channel}"
                else:
                    dy_outcomes = [
                        ShareTargetOutcome(
                            target_redacted=redact_identifier(friend_name) or "douyin",
                            channel=f"douyin:{dy_msg_out.channel}",
                            accepted=dy_msg_out.accepted,
                            skipped=not dy_msg_out.accepted and dy_msg_out.failed_count == 0,
                            reason=dy_msg_out.reason,
                        )
                    ]
                _tally(
                    outcomes=dy_outcomes,
                    delivered=dy_msg_out.delivered_count,
                    skipped=dy_msg_out.skipped_count,
                    failed=dy_msg_out.failed_count,
                )

        # ------------------------------------------------------------------
        # Step 2: QQ Channel (media download always cleaned up in finally!)
        # ------------------------------------------------------------------
        if want_qq:
            active_channels.append("qq")
            qq_mode = self.proactive_config.qq_share_mode
            qq_media_sent = False

            if qq_mode in ("video_only", "video_and_message"):
                qq_media_out = await self._send_qq_media_with_cleanup(digest=digest, media=media)
                qq_media_sent = qq_media_out.accepted
                qq_media_outcomes = list(qq_media_out.outcomes or [])
                if not qq_media_outcomes:
                    qq_media_outcomes = [
                        ShareTargetOutcome(
                            target_redacted="qq",
                            channel="qq_media",
                            accepted=False,
                            reason=qq_media_out.reason,
                        )
                    ]
                _tally(
                    outcomes=qq_media_outcomes,
                    delivered=qq_media_out.delivered_count,
                    skipped=qq_media_out.skipped_count,
                    failed=qq_media_out.failed_count,
                )

            if qq_mode in ("message_only", "video_and_message"):
                context_bits: list[str] = []
                if qq_mode == "video_and_message" and qq_media_sent:
                    context_bits.append("我刚把这条抖音视频直接发到了QQ聊天里")
                if douyin_card_sent and self.proactive_config.cross_channel_context_hint:
                    context_bits.append("我刚在抖音私信里把这条视频卡片分享给了对方")
                qq_note = "；".join(context_bits)

                qq_msg_out = await self.bridge.submit_proactive_share(
                    digest,
                    reason=reason,
                    platform_filter="aiocqhttp",
                    include_url=self.proactive_config.qq_message_include_url,
                    extra_context_note=qq_note,
                    administrator_test=administrator_test,
                )
                qq_msg_outcomes = list(qq_msg_out.outcomes or [])
                if qq_msg_outcomes:
                    for item in qq_msg_outcomes:
                        item.channel = f"qq:{item.channel}"
                else:
                    qq_msg_outcomes = [
                        ShareTargetOutcome(
                            target_redacted="qq",
                            channel=f"qq:{qq_msg_out.channel}",
                            accepted=qq_msg_out.accepted,
                            skipped=not qq_msg_out.accepted and qq_msg_out.failed_count == 0,
                            reason=qq_msg_out.reason,
                        )
                    ]
                _tally(
                    outcomes=qq_msg_outcomes,
                    delivered=qq_msg_out.delivered_count,
                    skipped=qq_msg_out.skipped_count,
                    failed=qq_msg_out.failed_count,
                )

        channel_label = "+".join(active_channels) if active_channels else "none"
        if total_delivered > 0:
            overall_reason = "ok"
        elif total_skipped > 0 and total_failed == 0:
            overall_reason = (
                combined_outcomes[0].reason if len(combined_outcomes) == 1 else "all_targets_skipped"
            )
        else:
            overall_reason = (
                combined_outcomes[0].reason if len(combined_outcomes) == 1 else "delivery_failed"
            )

        return ShareOutcome(
            accepted=total_delivered > 0,
            channel=channel_label,
            reason=overall_reason,
            delivered_count=total_delivered,
            skipped_count=total_skipped,
            failed_count=total_failed,
            outcomes=combined_outcomes,
        )

    async def _send_qq_media_with_cleanup(
        self,
        *,
        digest: VideoDigest,
        media: DouyinMedia | None,
    ) -> ShareOutcome:
        """Download video/note/cover into an auto-cleaned workdir, send to QQ, and delete in finally."""
        max_mb = max(1, int(self.proactive_config.qq_video_max_mb))
        max_bytes = max_mb * 1_000_000

        async with async_media_workdir(self.watch_config.temp_dir or None) as workdir:
            resolved_media = media
            if resolved_media is None and hasattr(self.http_transport, "fetch_media"):
                try:
                    resolved_media = await self.http_transport.fetch_media(
                        digest.aweme_id,
                        include_comments=False,
                        comment_count=0,
                    )
                except Exception as exc:
                    logger.warning("QQ media metadata refetch failed for %s: %s", digest.aweme_id, exc)
                    resolved_media = None

            video_path: Path | None = None
            note_paths: list[Path] | None = None
            cover_path: Path | None = None

            if resolved_media is not None:
                if resolved_media.media_type == "note" and hasattr(
                    self.http_transport, "download_note_images"
                ):
                    try:
                        note_paths = await self.http_transport.download_note_images(
                            resolved_media,
                            workdir / "qq_note",
                            max_images=min(6, self.watch_config.max_note_images),
                        )
                    except Exception as exc:
                        logger.warning("QQ note image download failed for %s: %s", digest.aweme_id, exc)
                elif hasattr(self.http_transport, "download_video"):
                    try:
                        video_path = await self.http_transport.download_video(
                            resolved_media,
                            workdir / f"qq_{digest.aweme_id}.mp4",
                            max_bytes=max_bytes,
                            prefer_lowbr=self.watch_config.prefer_lowbr,
                        )
                    except MediaTooLargeError as exc:
                        logger.info(
                            "Video %s exceeds QQ max_mb=%dMB (%s); degrading to cover+link.",
                            digest.aweme_id,
                            max_mb,
                            exc,
                        )
                    except Exception as exc:
                        logger.warning("QQ video download failed for %s: %s", digest.aweme_id, exc)

                if (
                    video_path is None
                    and not note_paths
                    and resolved_media.cover_url
                    and hasattr(self.http_transport, "_stream_download_file")
                ):
                    try:
                        cover_path = await self.http_transport._stream_download_file(
                            resolved_media.cover_url,
                            workdir / f"qq_cover_{digest.aweme_id}.jpg",
                            max_bytes=4_000_000,
                            min_bytes=256,
                        )
                    except Exception:
                        cover_path = None

            return await self.bridge.send_qq_video_media(
                digest,
                media_file_path=video_path,
                note_image_paths=note_paths,
                cover_image_path=cover_path,
                max_mb=max_mb,
            )

    async def _discover_candidates(
        self,
        *,
        keyword: str,
        limit: int,
    ) -> tuple[list[BrowseCandidate], list[HotTopic], list[str]]:
        candidates: list[BrowseCandidate] = []
        hot_topics: list[HotTopic] = []
        notes: list[str] = []

        browser_blocked, block_note = await self._browser_circuit_status()
        if browser_blocked:
            notes.append(block_note)

        can_browser = (
            self.browser_transport is not None
            and self.watch_config.browser_enabled
            and not browser_blocked
        )

        async def _safe_browser_search(kw: str, n: int) -> list[BrowseCandidate]:
            nonlocal browser_blocked, can_browser
            if not can_browser or self.browser_transport is None:
                return []
            try:
                return await self.browser_transport.search_videos(kw, limit=n)
            except CaptchaError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_CAPTCHA,
                    str(exc),
                    cooldown_seconds=self.proactive_config.captcha_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"触发验证码熔断，已暂停浏览器采集（{exc}）")
                return []
            except LoginWallError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_LOGIN_WALL,
                    str(exc),
                    cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"触发登录墙熔断，已暂停浏览器采集（{exc}）")
                return []
            except (BrowserUnavailableError, DouyinTransportError) as exc:
                notes.append(f"浏览器搜索「{kw}」未成功：{exc}")
                return []

        async def _safe_browser_feed(n: int) -> list[BrowseCandidate]:
            nonlocal browser_blocked, can_browser
            if not can_browser or self.browser_transport is None:
                return []
            try:
                return await self.browser_transport.browse_feed(limit=n)
            except CaptchaError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_CAPTCHA,
                    str(exc),
                    cooldown_seconds=self.proactive_config.captcha_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"触发验证码熔断，已暂停浏览器采集（{exc}）")
                return []
            except LoginWallError as exc:
                await self.store.open_circuit(
                    CIRCUIT_BROWSER_LOGIN_WALL,
                    str(exc),
                    cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
                )
                browser_blocked = True
                can_browser = False
                notes.append(f"触发登录墙熔断，已暂停浏览器采集（{exc}）")
                return []
            except (BrowserUnavailableError, DouyinTransportError) as exc:
                notes.append(f"浏览器推荐流获取未成功：{exc}")
                return []

        cleaned_kw = keyword.strip()
        if cleaned_kw:
            if not can_browser:
                notes.append("浏览器未启用或处于冷却中，无法按关键词搜索视频")
            else:
                candidates.extend(await _safe_browser_search(cleaned_kw, limit))
            return candidates, hot_topics, notes

        for source in self.proactive_config.browse_sources:
            src = source.strip().lower()
            if src == "hot_search":
                try:
                    hot_topics = await self.http_transport.fetch_hot_search(limit=10)
                except Exception as exc:
                    notes.append(f"热榜拉取失败：{exc}")
                if hot_topics and can_browser and len(candidates) < limit:
                    chosen_topic = self._pick_hot_topic(hot_topics)
                    if chosen_topic is not None:
                        found = await _safe_browser_search(chosen_topic.word, limit)
                        candidates.extend(found)
            elif src == "feed":
                if can_browser:
                    candidates.extend(await _safe_browser_feed(limit))
                else:
                    notes.append("推荐流需要浏览器后端（当前关闭或冷却中）")
            elif src == "interest_search":
                interests = self.proactive_config.interests
                if interests and can_browser:
                    kw = interests[self._interest_cursor % len(interests)]
                    self._interest_cursor += 1
                    candidates.extend(await _safe_browser_search(kw, limit))

        return candidates, hot_topics, notes

    def _pick_hot_topic(self, topics: list[HotTopic]) -> HotTopic | None:
        if not topics:
            return None
        interests = [kw.strip().lower() for kw in self.proactive_config.interests if kw.strip()]
        if interests:
            for topic in topics:
                word_l = topic.word.lower()
                if any(kw in word_l for kw in interests):
                    return topic
        return topics[0]

    async def triage_candidates(
        self,
        candidates: list[BrowseCandidate],
    ) -> list[BrowseCandidate]:
        """Stage 0 metadata triage + SQLite 3-layer deduplication."""
        deduped_by_id: dict[str, BrowseCandidate] = {}
        for cand in candidates:
            if cand.aweme_id and cand.aweme_id not in deduped_by_id:
                deduped_by_id[cand.aweme_id] = cand

        surviving: list[BrowseCandidate] = []
        for cand in deduped_by_id.values():
            chash = make_content_hash(cand.author_name, cand.desc)
            await self.store.record_discovered(
                cand.aweme_id,
                media_type=cand.media_type,
                source_channel=cand.source_channel,
                content_hash=chash,
                desc=cand.desc,
            )

            is_dup, _dup_reason = await self.store.is_duplicate(
                cand.aweme_id,
                content_hash=chash,
            )
            if is_dup:
                continue

            ok, score, skip_or_tag = score_browse_candidate(
                cand,
                interests=self.proactive_config.interests,
                max_duration_s=self.watch_config.max_video_duration_s,
            )
            if not ok:
                await self.store.mark_skipped(
                    cand.aweme_id,
                    reason=skip_or_tag,
                    media_type=cand.media_type,
                    source_channel=cand.source_channel,
                    content_hash=chash,
                    desc=cand.desc,
                )
                continue

            cand.triage_score = score
            surviving.append(cand)

        surviving.sort(key=lambda item: item.triage_score, reverse=True)
        return surviving

    async def run_once(
        self,
        *,
        keyword: str = "",
        dry_run: bool | None = None,
        respect_min_gap: bool = False,
        share_reason: str = "",
        channel_override: ChannelOverride = "all",
    ) -> BrowseRunResult:
        """Execute one full autonomous browse -> triage -> watch -> cross-channel share cycle."""
        eff_dry_run = self.proactive_config.dry_run if dry_run is None else dry_run

        async with self._run_lock:
            now_mono = self._clock()
            if (
                respect_min_gap
                and self._last_run_mono > 0
                and (now_mono - self._last_run_mono) < self.proactive_config.min_gap_seconds
            ):
                self._last_status = "min_gap_skipped"
                return BrowseRunResult(
                    status="min_gap_skipped",
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    notes=[f"距上次刷片不足 {self.proactive_config.min_gap_seconds} 秒"],
                )

            budget = await self.store.check_daily_budget(
                self.watch_config,
                for_share=not eff_dry_run,
            )
            if not budget.allowed:
                self._last_status = "budget_exceeded"
                return BrowseRunResult(
                    status="budget_exceeded",
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    notes=[f"已达今日额度上限：{budget.reason}"],
                )

            usage = budget.usage
            if usage["watches"] >= self.proactive_config.daily_watch_limit:
                self._last_status = "daily_watch_limit_reached"
                return BrowseRunResult(
                    status="daily_watch_limit_reached",
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    notes=[
                        f"今日观看数已达上限（{usage['watches']}/{self.proactive_config.daily_watch_limit}）"
                    ],
                )

            self._last_run_mono = now_mono
            candidates, hot_topics, notes = await self._discover_candidates(
                keyword=keyword,
                limit=self.proactive_config.max_candidates_per_run,
            )

            surviving = await self.triage_candidates(candidates)
            if not surviving:
                status = "hot_only" if hot_topics else "no_new_candidates"
                self._last_status = status
                return BrowseRunResult(
                    status=status,
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    hot_topics=hot_topics,
                    candidates_discovered=len(candidates),
                    candidates_after_triage=0,
                    notes=notes,
                )

            top = surviving[0]
            try:
                if top.media is not None:
                    watch_res = await self.watch_service.watch_media(
                        top.media,
                        source_channel=f"proactive:{top.source_channel}",
                        collect_thumbs=False,
                    )
                else:
                    watch_res = await self.watch_service.watch_ref(
                        top.aweme_id,
                        source_channel=f"proactive:{top.source_channel}",
                        collect_thumbs=False,
                    )
            except Exception as exc:
                await self.store.mark_failed(
                    top.aweme_id,
                    error=str(exc),
                    media_type=top.media_type,
                    source_channel=top.source_channel,
                )
                notes.append(f"观看候选作品 {top.aweme_id} 失败：{exc}")
                self._last_status = "watch_failed"
                return BrowseRunResult(
                    status="watch_failed",
                    keyword=keyword,
                    dry_run=eff_dry_run,
                    hot_topics=hot_topics,
                    candidates_discovered=len(candidates),
                    candidates_after_triage=len(surviving),
                    selected_candidate=top,
                    notes=notes,
                )

            digest = watch_res.digest
            if eff_dry_run:
                self._last_status = "watched_dry_run"
                return BrowseRunResult(
                    status="watched_dry_run",
                    keyword=keyword,
                    dry_run=True,
                    hot_topics=hot_topics,
                    candidates_discovered=len(candidates),
                    candidates_after_triage=len(surviving),
                    selected_candidate=top,
                    digest=digest,
                    notes=notes,
                )

            # Enforce proactive daily share limit (0 means shares disabled, watch-only)
            fresh_usage = await self.store.get_daily_usage()
            if (
                self.proactive_config.daily_share_limit <= 0
                or fresh_usage["shares"] >= self.proactive_config.daily_share_limit
            ):
                notes.append(
                    f"今日主动分享数已达上限（{fresh_usage['shares']}/{self.proactive_config.daily_share_limit}），仅完成观看"
                )
                self._last_status = "watched_share_capped"
                return BrowseRunResult(
                    status="watched_share_capped",
                    keyword=keyword,
                    dry_run=False,
                    hot_topics=hot_topics,
                    candidates_discovered=len(candidates),
                    candidates_after_triage=len(surviving),
                    selected_candidate=top,
                    digest=digest,
                    notes=notes,
                )

            effective_reason = share_reason or (
                f"来自抖音关键词「{top.keyword}」" if top.keyword else f"来自抖音{top.source_channel}"
            )
            outcome = await self.deliver_cross_channel_share(
                digest,
                media=watch_res.media or top.media,
                reason=effective_reason,
                channel_override=channel_override,
            )
            if outcome.accepted:
                await self.store.mark_shared(digest.aweme_id, digest=digest)
                await self.store.increment_usage(shares=1)
                self._last_status = "shared"
            else:
                self._last_status = f"share_{outcome.reason or 'skipped'}"

            return BrowseRunResult(
                status=self._last_status,
                keyword=keyword,
                dry_run=False,
                hot_topics=hot_topics,
                candidates_discovered=len(candidates),
                candidates_after_triage=len(surviving),
                selected_candidate=top,
                digest=digest,
                share_outcome=outcome,
                notes=notes,
            )

    async def share_url_or_keyword(
        self,
        target: str,
        *,
        channel_override: ChannelOverride = "all",
        administrator_test: bool = False,
    ) -> BrowseRunResult:
        """Watch a specific Douyin URL/ID (or browse a keyword) and push via cross-channel matrix."""
        cleaned = (target or "").strip()
        if not cleaned:
            return BrowseRunResult(
                status="invalid_target",
                notes=["请提供抖音链接、作品 ID 或关键词"],
            )

        is_direct = is_valid_aweme_id(cleaned) or bool(extract_douyin_refs_from_text(cleaned))
        if not is_direct:
            return await self.run_once(
                keyword=cleaned,
                dry_run=False,
                respect_min_gap=False,
                share_reason=f"手动触发关键词分享「{cleaned}」",
                channel_override=channel_override,
            )

        try:
            watch_res = await self.watch_service.watch_ref(
                cleaned,
                source_channel="manual_share",
                collect_thumbs=False,
            )
        except Exception as exc:
            return BrowseRunResult(
                status="watch_failed",
                notes=[f"作品解析失败：{exc}"],
            )

        outcome = await self.deliver_cross_channel_share(
            watch_res.digest,
            media=watch_res.media,
            reason="管理员手动测试主动分享",
            channel_override=channel_override,
            administrator_test=administrator_test,
        )
        if outcome.accepted:
            await self.store.mark_shared(watch_res.digest.aweme_id, digest=watch_res.digest)
            await self.store.increment_usage(shares=1)

        return BrowseRunResult(
            status="shared" if outcome.accepted else f"share_{outcome.reason or 'rejected'}",
            dry_run=False,
            candidates_discovered=1,
            candidates_after_triage=1,
            digest=watch_res.digest,
            share_outcome=outcome,
        )

    def status(self) -> dict[str, Any]:
        return {
            "auto_browse_enabled": self.proactive_config.auto_browse_enabled,
            "loop_running": self.is_running,
            "interval_minutes": self.proactive_config.interval_minutes,
            "jitter_minutes": self.proactive_config.jitter_minutes,
            "browse_sources": list(self.proactive_config.browse_sources),
            "daily_watch_limit": self.proactive_config.daily_watch_limit,
            "daily_share_limit": self.proactive_config.daily_share_limit,
            "dry_run": self.proactive_config.dry_run,
            "qq_share_mode": self.proactive_config.qq_share_mode,
            "qq_video_max_mb": self.proactive_config.qq_video_max_mb,
            "qq_message_include_url": self.proactive_config.qq_message_include_url,
            "douyin_share_mode": self.proactive_config.douyin_share_mode,
            "douyin_card_fallback_to_link": self.proactive_config.douyin_card_fallback_to_link,
            "douyin_target_friend_redacted": redact_identifier(self._resolve_douyin_friend_name()),
            "cross_channel_context_hint": self.proactive_config.cross_channel_context_hint,
            "last_status": self._last_status,
        }
