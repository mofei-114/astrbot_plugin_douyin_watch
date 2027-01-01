# -*- coding: utf-8 -*-
"""AstrBot plugin entry for astrbot_plugin_douyin_watch."""

from __future__ import annotations

import base64
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Image, Plain
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, StarTools
from astrbot.core.message.message_event_result import MessageChain

if __package__:
    from .douyin_watch.companion.bridge import (
        CompanionBridge,
        CompanionBridgeConfig,
        DouyinExtensionAPI,
        redact_identifier,
    )
    from .douyin_watch.companion.proactive import (
        ChannelOverride,
        ProactiveBrowseOrchestrator,
        ProactiveConfig,
    )
    from .douyin_watch.companion.reactive import (
        CIRCUIT_BROWSER_CAPTCHA,
        CIRCUIT_BROWSER_LOGIN_WALL,
        DouyinWatchService,
        ReactiveConfig,
        WatchResult,
    )
    from .douyin_watch.dm import adapter as _dm_adapter_module  # registers @register_platform_adapter("douyin")
    from .douyin_watch.dm.adapter import (
        bind_shared_runtime,
        get_active_douyin_adapter,
        unbind_shared_runtime,
    )
    from .douyin_watch.dm.client import DouyinDmClient
    from .douyin_watch.media import (
        VideoUnderstandingEngine,
        find_ffmpeg_tools,
        provider_supports_image,
    )
    from .douyin_watch.models import VALID_ANALYSIS_DEPTHS, AnalysisDepth, WatchConfig
    from .douyin_watch.store import WatchStore
    from .douyin_watch.transport import (
        BrowserUnavailableError,
        BrowserXhrTransport,
        CaptchaError,
        DouyinTransportError,
        HttpFastTransport,
        LoginWallError,
        SharedBrowserManager,
    )
    from .douyin_watch.url_parser import extract_douyin_refs_from_event
else:
    from douyin_watch.companion.bridge import (
        CompanionBridge,
        CompanionBridgeConfig,
        DouyinExtensionAPI,
        redact_identifier,
    )
    from douyin_watch.companion.proactive import (
        ChannelOverride,
        ProactiveBrowseOrchestrator,
        ProactiveConfig,
    )
    from douyin_watch.companion.reactive import (
        CIRCUIT_BROWSER_CAPTCHA,
        CIRCUIT_BROWSER_LOGIN_WALL,
        DouyinWatchService,
        ReactiveConfig,
        WatchResult,
    )
    from douyin_watch.dm import adapter as _dm_adapter_module  # registers @register_platform_adapter("douyin")
    from douyin_watch.dm.adapter import (
        bind_shared_runtime,
        get_active_douyin_adapter,
        unbind_shared_runtime,
    )
    from douyin_watch.dm.client import DouyinDmClient
    from douyin_watch.media import (
        VideoUnderstandingEngine,
        find_ffmpeg_tools,
        provider_supports_image,
    )
    from douyin_watch.models import VALID_ANALYSIS_DEPTHS, AnalysisDepth, WatchConfig
    from douyin_watch.store import WatchStore
    from douyin_watch.transport import (
        BrowserUnavailableError,
        BrowserXhrTransport,
        CaptchaError,
        DouyinTransportError,
        HttpFastTransport,
        LoginWallError,
        SharedBrowserManager,
    )
    from douyin_watch.url_parser import extract_douyin_refs_from_event

# Keep adapter module reference explicit so static analyzers preserve the import side effect.
_ = _dm_adapter_module

PLUGIN_NAME = "astrbot_plugin_douyin_watch"
PLUGIN_VERSION = "0.2.1"


def build_watch_config(
    plugin_config: Mapping[str, Any] | None,
    *,
    data_dir: Path,
) -> WatchConfig:
    """Translate nested `_conf_schema.json` plugin config into core `WatchConfig`."""
    cfg = plugin_config if isinstance(plugin_config, Mapping) else {}
    reac = cfg.get("reactive") if isinstance(cfg.get("reactive"), Mapping) else {}
    ext = cfg.get("extract") if isinstance(cfg.get("extract"), Mapping) else {}
    und = cfg.get("understanding") if isinstance(cfg.get("understanding"), Mapping) else {}
    brw = cfg.get("browser") if isinstance(cfg.get("browser"), Mapping) else {}
    pro = cfg.get("proactive") if isinstance(cfg.get("proactive"), Mapping) else {}
    dm = cfg.get("dm") if isinstance(cfg.get("dm"), Mapping) else {}
    pol = cfg.get("policy") if isinstance(cfg.get("policy"), Mapping) else {}

    def _int(d: Mapping[str, Any], key: str, default: int, lo: int = 0) -> int:
        try:
            return max(lo, int(d.get(key, default)))
        except (TypeError, ValueError):
            return default

    def _float(d: Mapping[str, Any], key: str, default: float, lo: float = 0.0) -> float:
        try:
            return max(lo, float(d.get(key, default)))
        except (TypeError, ValueError):
            return default

    def _bool(d: Mapping[str, Any], key: str, default: bool) -> bool:
        val = d.get(key, default)
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("1", "true", "yes", "on")

    fetch_comments = _bool(ext, "fetch_comments", True)
    comments_count = _int(ext, "comments_count", 8, lo=0) if fetch_comments else 0
    daily_watch_limit = _int(pro, "daily_watch_limit", 20, lo=1)
    daily_share_limit = _int(pro, "daily_share_limit", 2, lo=0)
    max_video_mb = _int(ext, "max_video_bytes_mb", 25, lo=1)
    max_duration_s = _int(ext, "max_duration_s", 120, lo=10)
    cache_ttl_hours = _int(reac, "cache_ttl_hours", 24, lo=0)
    captcha_cooldown_min = _int(pol, "captcha_cooldown_minutes", 120, lo=1)

    flat: dict[str, Any] = {
        "analysis_depth": str(ext.get("analysis_depth") or "standard").strip().lower(),
        "enable_native_video": _bool(und, "try_native_video", True),
        "enable_native_audio": _bool(und, "try_native_audio", True),
        "stt_provider_id": str(und.get("stt_provider_id") or "").strip(),
        "frames_target": _int(ext, "frames_target", 0, lo=0),
        "frame_max_edge": _int(ext, "frame_max_edge", 0, lo=0),
        "native_video_max_duration_s": float(max_duration_s),
        "max_download_bytes": max_video_mb * 1_000_000,
        "max_video_duration_s": float(max(300, max_duration_s * 2)),
        "max_note_images": _int(ext, "max_note_images", 6, lo=1),
        "comment_count": comments_count,
        "prefer_lowbr": _bool(ext, "prefer_lowbr", True),
        "browser_enabled": _bool(brw, "enable_browser_fallback", True),
        "browser_headless": _bool(brw, "headless", False),
        "browser_channel": str(brw.get("channel") or "msedge").strip() or "msedge",
        "browser_user_data_dir": str(data_dir / "browser_profile"),
        "browser_idle_close_s": float(_int(brw, "idle_close_seconds", 180, lo=15)),
        "browser_max_runs_before_restart": _int(brw, "max_runs_before_recycle", 15, lo=1),
        "browser_nav_timeout_s": float(_int(brw, "page_timeout_s", 25, lo=5)),
        "browser_xhr_wait_s": float(min(20, _int(brw, "page_timeout_s", 25, lo=5))),
        "provider_id": str(und.get("vision_provider_id") or "").strip(),
        "fallback_provider_ids": und.get("fallback_provider_ids") or [],
        "max_output_tokens": max(2048, _int(und, "max_output_tokens", 4096, lo=2048)),
        "llm_timeout_s": float(_int(und, "understanding_timeout_s", 45, lo=5)),
        "stream_native_video": _bool(und, "stream_native_video", True),
        "stream_chunk_idle_timeout_s": _float(und, "stream_chunk_idle_timeout_s", 15.0, lo=2.0),
        "digest_cache_ttl_s": cache_ttl_hours * 3600,
        "daily_watch_soft_cap": daily_watch_limit,
        "daily_watch_hard_cap": max(40, daily_watch_limit * 2),
        "daily_share_cap": daily_share_limit,
        "circuit_breaker_cooldown_s": captcha_cooldown_min * 60,
        "temp_dir": str(data_dir / "tmp"),
        # Douyin DM settings wired from dm.* & proactive.*
        "dm_watched_conversations": dm.get("watched_conversations") or [],
        "dm_active_poll_seconds": _float(dm, "active_poll_seconds", 4.0, lo=2.0),
        "dm_idle_poll_seconds": _float(dm, "idle_poll_seconds", 18.0, lo=5.0),
        "dm_daily_recycle_hour": min(23, _int(dm, "daily_recycle_hour", 4, lo=0)),
        "dm_inter_bubble_delay_min_s": _float(dm, "inter_bubble_delay_min_s", 1.2, lo=0.0),
        "dm_inter_bubble_delay_max_s": _float(dm, "inter_bubble_delay_max_s", 2.8, lo=0.0),
        "dm_login_timeout_s": _int(dm, "login_timeout_s", 180, lo=30),
        "dm_share_friend_name": str(pro.get("douyin_target_friend_name") or "").strip(),
        "dm_card_fallback_to_link": _bool(pro, "douyin_card_fallback_to_link", True),
    }
    return WatchConfig.from_mapping(flat)


def _extract_command_tail(
    event: AstrMessageEvent,
    subcommands: tuple[str, ...],
    fallback: str = "",
) -> str:
    """Recover full multi-word arguments (such as Douyin share copy or cookie strings) from message_str."""
    raw = str(getattr(event, "message_str", "") or "").strip()
    if raw:
        alt = "|".join(re.escape(s) for s in subcommands)
        match = re.search(
            rf"(?:^|[/!！.\s])douyin\s+(?:{alt})(?:\s+([\s\S]+))?$",
            raw,
            flags=re.IGNORECASE,
        )
        if match and match.group(1):
            return match.group(1).strip()
    return (fallback or "").strip()


def _parse_share_target_and_channel(raw_args: str) -> tuple[str, ChannelOverride]:
    """Parse `<target> [all|qq|douyin]` cleanly, preserving URLs/share text with spaces."""
    cleaned = (raw_args or "").strip()
    if not cleaned:
        return "", "all"
    tokens = cleaned.rsplit(None, 1)
    if len(tokens) == 2 and tokens[1].lower() in ("all", "qq", "douyin"):
        return tokens[0].strip(), tokens[1].lower()  # type: ignore[return-value]
    return cleaned, "all"


def _is_event_admin(event: AstrMessageEvent) -> bool:
    check = getattr(event, "is_admin", None)
    if callable(check):
        try:
            return bool(check())
        except Exception:
            return False
    return False


class DouyinWatchPlugin(Star):
    """抖音观看、抖音私信平台适配与陪伴联动插件（零侵入对接 private_companion v7.5.2）。"""

    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(context)
        self.config: Mapping[str, Any] = config if config is not None else {}
        self.data_dir: Path | None = None
        self.watch_config: WatchConfig | None = None
        self.reactive_config: ReactiveConfig = ReactiveConfig.from_plugin_config(self.config)
        self.proactive_config: ProactiveConfig = ProactiveConfig.from_plugin_config(self.config)
        self.bridge_config: CompanionBridgeConfig = CompanionBridgeConfig.from_plugin_config(
            self.config
        )

        self.store: WatchStore | None = None
        self.http_transport: HttpFastTransport | None = None
        self.shared_browser: SharedBrowserManager | None = None
        self.dm_client: DouyinDmClient | None = None
        self.browser_transport: BrowserXhrTransport | None = None
        self.understand_engine: VideoUnderstandingEngine | None = None
        self.bridge: CompanionBridge = CompanionBridge(self.context, self.bridge_config)
        self.reactive: DouyinWatchService | None = None
        self.proactive: ProactiveBrowseOrchestrator | None = None

        # Sync inspection API for companion / monitoring tools
        self.extension_api: DouyinExtensionAPI = DouyinExtensionAPI(PLUGIN_VERSION, self.bridge)

    def _resolve_data_dir(self) -> Path:
        try:
            return StarTools.get_data_dir(PLUGIN_NAME)
        except Exception:
            fallback = Path(tempfile.gettempdir()) / PLUGIN_NAME
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback

    async def initialize(self) -> None:
        """Initialize SQLite store, ONE shared browser, DM client, transports, and proactive loop."""
        self.data_dir = self._resolve_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.watch_config = build_watch_config(self.config, data_dir=self.data_dir)
        self.reactive_config = ReactiveConfig.from_plugin_config(self.config)
        self.proactive_config = ProactiveConfig.from_plugin_config(self.config)
        self.bridge_config = CompanionBridgeConfig.from_plugin_config(self.config)

        db_path = self.data_dir / "douyin_watch.sqlite3"
        self.store = WatchStore(db_path, tz_name=self.proactive_config.usage_timezone)
        await self.store.initialize()

        self.http_transport = HttpFastTransport(self.watch_config)

        # ONE shared persistent Patchright+Edge manager shared by BrowserXhr, DM adapter & hover-share
        self.shared_browser = SharedBrowserManager(self.watch_config)
        self.dm_client = DouyinDmClient(self.shared_browser, self.watch_config)
        self.browser_transport = BrowserXhrTransport(
            self.watch_config, shared_browser=self.shared_browser
        )

        # Bind shared runtime to any running/future DouyinPlatformAdapter
        bind_shared_runtime(
            self.shared_browser,
            self.dm_client,
            watch_config=self.watch_config,
            temp_dir=self.data_dir / "tmp",
            peer_map_path=self.data_dir / "dm_peer_map.json",
        )

        self.understand_engine = VideoUnderstandingEngine(self.context, self.watch_config)
        self.bridge = CompanionBridge(self.context, self.bridge_config)
        self.extension_api = DouyinExtensionAPI(PLUGIN_VERSION, self.bridge)

        self.reactive = DouyinWatchService(
            context=self.context,
            http_transport=self.http_transport,
            browser_transport=self.browser_transport,
            understand_engine=self.understand_engine,
            store=self.store,
            watch_config=self.watch_config,
            reactive_config=self.reactive_config,
            thumb_cache_dir=self.data_dir / "cache" / "thumbs",
        )

        self.proactive = ProactiveBrowseOrchestrator(
            http_transport=self.http_transport,
            browser_transport=self.browser_transport,
            watch_service=self.reactive,
            bridge=self.bridge,
            store=self.store,
            watch_config=self.watch_config,
            proactive_config=self.proactive_config,
            dm_client=self.dm_client,
        )

        if self.proactive_config.auto_browse_enabled:
            self.proactive.start()

        logger.info(
            "[%s] v%s initialized (data_dir=%s, auto_browse=%s, qq_share=%s, douyin_share=%s)",
            PLUGIN_NAME,
            PLUGIN_VERSION,
            self.data_dir,
            self.proactive_config.auto_browse_enabled,
            self.proactive_config.qq_share_mode,
            self.proactive_config.douyin_share_mode,
        )

    async def terminate(self) -> None:
        """Cleanly cancel background tasks and close DM client, shared browser, HTTP, and SQLite."""
        unbind_shared_runtime()

        if self.proactive is not None:
            try:
                await self.proactive.stop()
            except Exception as exc:
                logger.warning("[%s] Error stopping proactive task: %s", PLUGIN_NAME, exc)

        if self.dm_client is not None:
            try:
                await self.dm_client.close()
            except Exception as exc:
                logger.warning("[%s] Error closing DM client: %s", PLUGIN_NAME, exc)

        if self.browser_transport is not None:
            try:
                await self.browser_transport.close()
            except Exception as exc:
                logger.warning("[%s] Error closing browser transport: %s", PLUGIN_NAME, exc)

        if self.shared_browser is not None:
            try:
                await self.shared_browser.close()
            except Exception as exc:
                logger.warning("[%s] Error closing shared browser: %s", PLUGIN_NAME, exc)

        if self.http_transport is not None:
            try:
                await self.http_transport.close()
            except Exception as exc:
                logger.warning("[%s] Error closing HTTP transport: %s", PLUGIN_NAME, exc)

        if self.store is not None:
            try:
                await self.store.close()
            except Exception as exc:
                logger.warning("[%s] Error closing SQLite store: %s", PLUGIN_NAME, exc)

        logger.info("[%s] terminated cleanly", PLUGIN_NAME)

    async def _ensure_initialized(self) -> None:
        if self.reactive is None or self.store is None:
            await self.initialize()

    # ------------------------------------------------------------------
    # Reactive LLM Request Hook (priority=100000: after private_companion 250000)
    # ------------------------------------------------------------------

    @filter.on_llm_request(priority=100000)
    async def on_llm_request_douyin(
        self,
        event: AstrMessageEvent,
        req: ProviderRequest,
    ) -> None:
        """Automatically watch Douyin links/cards (QQ & Douyin DM) and inject grounded context."""
        if self.reactive is None:
            return
        await self.reactive.handle_llm_request(event, req)

    # ------------------------------------------------------------------
    # LLM Tools (auto-preserved by private_companion inject_core_reply_tools)
    # ------------------------------------------------------------------

    def _build_watch_tool_result(
        self,
        event: AstrMessageEvent,
        result: WatchResult,
    ) -> Any:
        digest = result.digest
        canonical_url = digest.share_url or f"https://www.douyin.com/video/{digest.aweme_id}"
        text = (
            f"{digest.to_prompt_block(max_chars=2200)}\n"
            f"原链接：{canonical_url}"
            + ("（命中缓存）" if result.from_cache else "")
        )

        if (
            self.reactive_config.inject_keyframes_to_chat
            and result.thumb_paths
            and self._chat_supports_images(event)
        ):
            try:
                from mcp.types import CallToolResult, ImageContent, TextContent

                contents: list[Any] = [TextContent(type="text", text=text)]
                for thumb in result.thumb_paths[: min(2, self.reactive_config.max_chat_keyframes)]:
                    try:
                        raw = thumb.read_bytes()
                        if raw:
                            contents.append(
                                ImageContent(
                                    type="image",
                                    data=base64.b64encode(raw).decode("ascii"),
                                    mimeType="image/jpeg",
                                )
                            )
                    except OSError:
                        continue
                if len(contents) > 1:
                    return CallToolResult(content=contents)
            except ImportError:
                pass
        return text

    def _chat_supports_images(self, event: AstrMessageEvent) -> bool:
        umo = getattr(event, "unified_msg_origin", None)
        getter = getattr(self.context, "get_using_provider", None)
        if callable(getter):
            try:
                prov = getter(umo=umo)
                if prov is not None:
                    return provider_supports_image(prov)
            except Exception:
                pass
        return True

    @filter.llm_tool(name="douyin_watch")
    async def douyin_watch(
        self,
        event: AstrMessageEvent,
        url: str,
        depth: str = "standard",
    ) -> Any:
        """观看并解读一条指定的抖音视频或图文作品（支持短链、长链、分享文案或数字作品ID），返回真实看过的画面、口播、配乐与热评摘要。

        Args:
            url(string): 抖音视频或图文链接、完整分享文案，或 15-22 位数字作品 ID
            depth(string): 分析深度，可选 lean（极速）、standard（默认均衡）、deep（深度细节）
        """
        await self._ensure_initialized()
        assert self.reactive is not None
        cleaned_depth: AnalysisDepth = (
            depth.strip().lower()
            if isinstance(depth, str) and depth.strip().lower() in VALID_ANALYSIS_DEPTHS
            else "standard"
        )  # type: ignore[assignment]
        try:
            result = await self.reactive.watch_ref(
                url,
                depth=cleaned_depth,
                source_channel="llm_tool",
                collect_thumbs=True,
            )
            return self._build_watch_tool_result(event, result)
        except Exception as exc:
            logger.warning("[%s] douyin_watch tool failed: %s", PLUGIN_NAME, exc)
            return f"观看该抖音作品失败：{exc}"

    @filter.llm_tool(name="douyin_hot")
    async def douyin_hot(
        self,
        event: AstrMessageEvent,
        limit: int = 10,
    ) -> str:
        """获取当前抖音实时热搜榜单话题（纯 HTTP 极速拉取，不依赖浏览器）。

        Args:
            limit(number): 返回的热榜条数（1 到 30，默认 10）
        """
        await self._ensure_initialized()
        assert self.http_transport is not None
        n = max(1, min(30, int(limit or 10)))
        try:
            topics = await self.http_transport.fetch_hot_search(limit=n)
            if not topics:
                return "当前未获取到抖音热榜数据。"
            lines = ["【抖音实时热榜】"]
            for idx, item in enumerate(topics, start=1):
                hot_str = f"（热度 {item.hot_value:,}）" if item.hot_value > 0 else ""
                label_str = f"[{item.label}] " if item.label else ""
                lines.append(f"{idx}. {label_str}{item.word}{hot_str}")
            return "\n".join(lines)
        except Exception as exc:
            logger.warning("[%s] douyin_hot tool failed: %s", PLUGIN_NAME, exc)
            return f"获取抖音热榜失败：{exc}"

    @filter.llm_tool(name="douyin_browse")
    async def douyin_browse(
        self,
        event: AstrMessageEvent,
        keyword: str = "",
        limit: int = 5,
    ) -> str:
        """浏览抖音推荐流或按关键词搜索抖音视频候选列表（按需通过隐身浏览器拦截 XHR 接口，受熔断保护）。

        Args:
            keyword(string): 可选搜索关键词；留空时拉取抖音推荐流
            limit(number): 返回的最大候选视频数（1 到 15，默认 5）
        """
        await self._ensure_initialized()
        assert self.store is not None
        if self.browser_transport is None or self.watch_config is None or not self.watch_config.browser_enabled:
            return "当前未启用浏览器后端（browser.enable_browser_fallback=false），无法刷推荐流或搜索视频；可使用 douyin_hot 查看热榜或 douyin_watch 观看具体链接。"

        for key in (CIRCUIT_BROWSER_CAPTCHA, CIRCUIT_BROWSER_LOGIN_WALL):
            is_open, reason, remaining = await self.store.is_circuit_open(key)
            if is_open:
                return f"浏览器采集当前处于熔断冷却中（{key}，剩余约 {max(1, int(remaining // 60))} 分钟：{reason}），暂不触发访问。"

        n = max(1, min(15, int(limit or 5)))
        cleaned_kw = (keyword or "").strip()
        try:
            if cleaned_kw:
                candidates = await self.browser_transport.search_videos(cleaned_kw, limit=n)
                header = f"【抖音搜索候选：{cleaned_kw}】"
            else:
                candidates = await self.browser_transport.browse_feed(limit=n)
                header = "【抖音推荐流候选】"
        except CaptchaError as exc:
            await self.store.open_circuit(
                CIRCUIT_BROWSER_CAPTCHA,
                str(exc),
                cooldown_seconds=self.proactive_config.captcha_cooldown_s,
            )
            return f"触发抖音安全验证，已自动熔断冷却（绝不绕过验证码）：{exc}"
        except LoginWallError as exc:
            await self.store.open_circuit(
                CIRCUIT_BROWSER_LOGIN_WALL,
                str(exc),
                cooldown_seconds=self.proactive_config.login_wall_cooldown_s,
            )
            return f"触发抖音登录墙拦截，已自动熔断冷却：{exc}"
        except (BrowserUnavailableError, DouyinTransportError) as exc:
            return f"抖音浏览暂不可用：{exc}"

        if not candidates:
            return f"{header}\n未获取到可用候选作品。"

        lines = [header]
        for idx, cand in enumerate(candidates, start=1):
            dur = f"{cand.duration_s:.0f}s" if cand.duration_s > 0 else cand.media_type
            author = f"@{cand.author_name}" if cand.author_name else "未知作者"
            title = (cand.desc or "（无文案）").replace("\n", " ")[:90]
            lines.append(
                f"{idx}. [{dur}] {author}：{title} | 赞 {cand.stats.digg_count} | {cand.share_url}"
            )
        lines.append("提示：如需详细查看其中某条作品的画面与内容，请传入链接调用 douyin_watch。")
        return "\n".join(lines)

    @filter.llm_tool(name="douyin_selftest")
    async def douyin_selftest(self, event: AstrMessageEvent) -> str:
        """运行抖音观看插件全链路非破坏性自检（检测 HTTP 极速通道、FFmpeg、视觉理解模型、共享浏览器与 private_companion 桥接状态）。"""
        await self._ensure_initialized()
        return await self._run_selftest_report()

    # ------------------------------------------------------------------
    # Diagnostics & Status Formatting
    # ------------------------------------------------------------------

    async def _run_selftest_report(self) -> str:
        assert self.http_transport is not None
        assert self.understand_engine is not None
        assert self.store is not None
        assert self.watch_config is not None

        lines: list[str] = [f"【{PLUGIN_NAME} v{PLUGIN_VERSION} 全链路自检】"]

        # 1. HTTP Fast-Path
        http_health = await self.http_transport.health_check()
        http_mark = "PASS" if http_health.ok else "FAIL"
        lines.append(
            f"1. HTTP 极速通道：[{http_mark}] {http_health.message} ({http_health.latency_ms:.0f}ms)"
        )

        # 2. FFmpeg / ffprobe
        ffmpeg_bin, ffprobe_bin = find_ffmpeg_tools(
            self.watch_config.ffmpeg_path, self.watch_config.ffprobe_path
        )
        ff_mark = "PASS" if (ffmpeg_bin and ffprobe_bin) else "WARN"
        lines.append(
            f"2. FFmpeg 工具链：[{ff_mark}] ffmpeg={'已找到' if ffmpeg_bin else '缺失'}, "
            f"ffprobe={'已找到' if ffprobe_bin else '缺失'}"
        )

        # 3. Vision / Native Video Providers
        vision_provs = self.understand_engine.select_vision_providers(require_audio=False)
        native_provs = self.understand_engine.select_native_video_providers()
        vision_ids = [pid for pid, _ in vision_provs[:5]]
        native_ids = [f"{pid}({kind})" for pid, _, kind in native_provs[:5]]
        v_mark = "PASS" if vision_provs else "WARN"
        lines.append(
            f"3. 多模态模型路由：[{v_mark}] 视觉可用={len(vision_provs)} {vision_ids or '[]'} | "
            f"原生视频候选={len(native_provs)} {native_ids or '[]'} | "
            f"流式={'开' if self.watch_config.stream_native_video else '关'}"
            f"(块间{self.watch_config.stream_chunk_idle_timeout_s:.0f}s/总计{self.watch_config.llm_timeout_s:.0f}s) | "
            f"STT指定={self.watch_config.stt_provider_id or '自动'}"
        )

        # 4. Shared browser backend (non-destructive; respects open circuit breaker)
        open_circuits = await self.store.list_open_circuits()
        circuit_keys = {c["key"] for c in open_circuits}
        if not self.watch_config.browser_enabled:
            lines.append("4. 共享浏览器后端：[SKIP] 已在配置中禁用（browser.enable_browser_fallback=false）")
        elif CIRCUIT_BROWSER_CAPTCHA in circuit_keys or CIRCUIT_BROWSER_LOGIN_WALL in circuit_keys:
            lines.append(f"4. 共享浏览器后端：[HOLD] 熔断冷却中（{', '.join(sorted(circuit_keys))}），跳过拉起")
        elif self.shared_browser is not None:
            br_health = await self.shared_browser.health_check()
            br_mark = "PASS" if br_health.ok else "WARN"
            lines.append(
                f"4. 共享浏览器后端：[{br_mark}] {br_health.message} ({br_health.latency_ms:.0f}ms) | "
                f"DM登录={self.shared_browser.is_logged_in}"
            )
        else:
            lines.append("4. 共享浏览器后端：[WARN] 未初始化")

        # 5. private_companion Bridge
        bstat = self.bridge.status()
        if bstat["path_1a_available"]:
            c_mark = "PASS"
            c_desc = (
                f"已联动 private_companion {bstat['private_companion_version']} "
                f"(via {bstat['discovery_source']}, Path 1A 就绪, "
                f"平台分布={bstat['target_platforms']}, "
                f"目标={bstat['pairing_targets_redacted'] or bstat['pairing_targets_count']})"
            )
        elif bstat["private_companion_loaded"]:
            c_mark = "WARN"
            c_desc = (
                f"已发现 private_companion {bstat['private_companion_version']}，"
                f"但 Path 1A 未就绪（v2_types={bstat['v2_types_ready']}, targets={bstat['pairing_targets_count']}）"
            )
        elif bstat["standalone_fallback_configured"]:
            c_mark = "PASS"
            c_desc = f"未加载 private_companion，已配置独立模式兜底 UMO（{bstat['standalone_fallback_count']} 个）"
        else:
            c_mark = "INFO"
            c_desc = "未检测到 private_companion，且未配置独立兜底 UMO（被动观看与指令仍完全可用）"
        lines.append(f"5. 陪伴桥接层：[{c_mark}] {c_desc}")

        # 6. SQLite Store & Daily Usage
        usage = await self.store.get_daily_usage()
        lines.append(
            f"6. SQLite 持久化：[PASS] 今日观看={usage['watches']} / 分享={usage['shares']} / "
            f"估算tokens={usage['tokens_est']} | 活跃熔断={len(open_circuits)}"
        )
        return "\n".join(lines)

    async def _build_status_report(self) -> str:
        assert self.store is not None
        assert self.proactive is not None

        usage = await self.store.get_daily_usage()
        open_circuits = await self.store.list_open_circuits()
        bstat = self.bridge.status()
        pstat = self.proactive.status()

        lines: list[str] = [
            f"【抖音观看插件状态 v{PLUGIN_VERSION}】",
            f"- 今日计数：观看 {usage['watches']}/{self.proactive_config.daily_watch_limit} | "
            f"分享 {usage['shares']}/{self.proactive_config.daily_share_limit} | "
            f"估算 tokens {usage['tokens_est']}",
            f"- 被动注入：enable={self.reactive_config.enable}, auto_inject={self.reactive_config.auto_inject_on_link}, "
            f"keyframes={self.reactive_config.inject_keyframes_to_chat}(max={self.reactive_config.max_chat_keyframes}), "
            f"timeout={self.reactive_config.request_timeout_s:.0f}s",
            f"- 自主刷片：auto={pstat['auto_browse_enabled']}, running={pstat['loop_running']}, "
            f"interval={pstat['interval_minutes']}m±{pstat['jitter_minutes']}m, "
            f"dry_run={pstat['dry_run']}, last={pstat['last_status']}",
            f"- 跨端分享矩阵：QQ={pstat['qq_share_mode']} (max={pstat['qq_video_max_mb']}MB, url={pstat['qq_message_include_url']}) | "
            f"抖音={pstat['douyin_share_mode']} (fallback_link={pstat['douyin_card_fallback_to_link']}, "
            f"cross_hint={pstat['cross_channel_context_hint']})",
            f"- 陪伴联动：loaded={bstat['private_companion_loaded']}({bstat['private_companion_version']}), "
            f"path_1a={bstat['path_1a_available']}, platforms={bstat['target_platforms']}, "
            f"targets={bstat['pairing_targets_redacted']}, owner={bstat['source_owner']}, "
            f"purpose={bstat['contact_purpose']}, reality_active={bstat['reality_fallback_active']}, "
            f"standalone_umos={bstat['standalone_fallback_count']}",
        ]
        if open_circuits:
            cb_parts = [f"{c['key']}({c['reason']})" for c in open_circuits]
            lines.append("- 活跃熔断器：" + "；".join(cb_parts))
        else:
            lines.append("- 活跃熔断器：无")
        return "\n".join(lines)

    async def _build_dm_status_report(self) -> str:
        assert self.proactive is not None
        assert self.watch_config is not None

        mgr_snap = (
            self.shared_browser.status_snapshot()
            if self.shared_browser is not None
            else {"context_open": False, "is_logged_in": False, "captcha_tripped": False}
        )
        adapter = get_active_douyin_adapter()
        adapter_snap = adapter.status_snapshot() if adapter is not None else None
        pstat = self.proactive.status()

        watched = (
            adapter_snap["watched_conversations"]
            if adapter_snap is not None
            else list(self.watch_config.dm_watched_conversations)
        )
        watched_redacted = [redact_identifier(w) for w in watched]

        lines: list[str] = [
            f"【抖音私信与跨端矩阵状态 v{PLUGIN_VERSION}】",
            f"- 共享浏览器：running={bool(mgr_snap.get('context_open', False))}, "
            f"logged_in={bool(mgr_snap.get('is_logged_in', False))}, "
            f"dm_pinned={bool(mgr_snap.get('dm_pinned', False))}, "
            f"captcha_tripped={bool(mgr_snap.get('captcha_tripped', False))}, "
            f"runs={mgr_snap.get('runs_since_start', 0)}",
        ]
        if adapter_snap is not None:
            lines.append(
                f"- 私信适配器：已激活 id={adapter_snap['platform_id']}, "
                f"status={adapter_snap['status']}, poll={adapter_snap['poll_state']}, "
                f"client_healthy={adapter_snap['client_healthy']}, "
                f"轮询={adapter_snap['active_poll_seconds']:.0f}s/{adapter_snap['idle_poll_seconds']:.0f}s"
            )
        else:
            lines.append("- 私信适配器：未启动（可在 AstrBot 平台管理中添加 type=douyin 平台实例并启用）")
        lines.append(f"- 白名单会话（已脱敏）：{watched_redacted or '[]'}（共 {len(watched)} 个）")
        lines.append(
            f"- 分享矩阵：QQ={pstat['qq_share_mode']} | 抖音={pstat['douyin_share_mode']} | "
            f"卡片失败回退链接={pstat['douyin_card_fallback_to_link']} | "
            f"跨端语境提示={pstat['cross_channel_context_hint']}"
        )
        if mgr_snap.get("captcha_tripped"):
            lines.append(f"- 验证码告警：{mgr_snap.get('captcha_reason') or '已暂停，请人工验证后执行 /douyin reset_breaker'}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # /douyin Command Group (NO @filter.platform_adapter_type!)
    # ------------------------------------------------------------------

    @filter.command_group("douyin")
    def douyin(self):
        """抖音观看、私信与陪伴联动指令组。"""

    @douyin.command("watch")
    async def cmd_watch(self, event: AstrMessageEvent, target: str = ""):
        """手动观看并输出抖音视频/图文解读摘要。"""
        await self._ensure_initialized()
        assert self.reactive is not None

        raw_target = _extract_command_tail(event, ("watch",), fallback=target)
        if not raw_target:
            refs = extract_douyin_refs_from_event(event)
            if refs:
                raw_target = refs[0].raw_url
        if not raw_target:
            yield event.plain_result("用法：/douyin watch <抖音链接、分享文案或作品ID>")
            return

        try:
            res = await self.reactive.watch_ref(
                raw_target,
                source_channel="command_watch",
                collect_thumbs=False,
            )
            canonical = res.digest.share_url or f"https://www.douyin.com/video/{res.digest.aweme_id}"
            cache_note = "（缓存命中）" if res.from_cache else ""
            yield event.plain_result(
                f"{res.digest.to_prompt_block(max_chars=1800)}\n链接：{canonical}{cache_note}"
            )
        except Exception as exc:
            logger.warning("[%s] /douyin watch failed: %s", PLUGIN_NAME, exc)
            yield event.plain_result(f"观看失败：{exc}")

    @douyin.command("hot")
    async def cmd_hot(self, event: AstrMessageEvent, limit: int = 10):
        """查看当前抖音实时热榜。"""
        await self._ensure_initialized()
        assert self.http_transport is not None

        n = max(1, min(30, int(limit or 10)))
        try:
            topics = await self.http_transport.fetch_hot_search(limit=n)
            if not topics:
                yield event.plain_result("暂未获取到抖音热榜。")
                return
            lines = ["【抖音实时热榜】"]
            for idx, item in enumerate(topics, start=1):
                hot_str = f"（{item.hot_value:,}）" if item.hot_value > 0 else ""
                lines.append(f"{idx}. {item.word}{hot_str}")
            yield event.plain_result("\n".join(lines))
        except Exception as exc:
            logger.warning("[%s] /douyin hot failed: %s", PLUGIN_NAME, exc)
            yield event.plain_result(f"拉取热榜失败：{exc}")

    @douyin.command("browse")
    async def cmd_browse(self, event: AstrMessageEvent, keyword: str = ""):
        """手动执行一次自主刷片周期（可选指定关键词）。"""
        await self._ensure_initialized()
        assert self.proactive is not None

        kw = _extract_command_tail(event, ("browse",), fallback=keyword)
        try:
            res = await self.proactive.run_once(keyword=kw, respect_min_gap=False)
            yield event.plain_result(res.format_summary())
        except Exception as exc:
            logger.warning("[%s] /douyin browse failed: %s", PLUGIN_NAME, exc)
            yield event.plain_result(f"刷片执行失败：{exc}")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @douyin.command("share", alias={"share_test"})
    async def cmd_share(self, event: AstrMessageEvent, target: str = ""):
        """[管理员] 观看指定链接/关键词并按跨端分享矩阵推送（支持尾缀 all|qq|douyin）。"""
        if not _is_event_admin(event):
            yield event.plain_result("仅管理员可执行 /douyin share 指令。")
            return
        await self._ensure_initialized()
        assert self.proactive is not None

        raw_tail = _extract_command_tail(event, ("share", "share_test"), fallback=target)
        parsed_target, channel_override = _parse_share_target_and_channel(raw_tail)
        if not parsed_target:
            yield event.plain_result("用法：/douyin share <抖音链接、作品ID或关键词> [all|qq|douyin]")
            return

        try:
            res = await self.proactive.share_url_or_keyword(
                parsed_target,
                channel_override=channel_override,
                administrator_test=False,
            )
            yield event.plain_result(res.format_summary())
        except Exception as exc:
            logger.warning("[%s] /douyin share failed: %s", PLUGIN_NAME, exc)
            yield event.plain_result(f"主动分享测试失败：{exc}")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @douyin.command("dm_login")
    async def cmd_dm_login(self, event: AstrMessageEvent):
        """[管理员] 截取抖音登录二维码并发送到当前聊天扫码登录（务必使用专用小号）。"""
        if not _is_event_admin(event):
            yield event.plain_result("仅管理员可执行 /douyin dm_login 指令。")
            return
        await self._ensure_initialized()
        assert self.shared_browser is not None
        assert self.watch_config is not None
        assert self.store is not None

        if not self.watch_config.browser_enabled:
            yield event.plain_result("当前已禁用浏览器后端（browser.enable_browser_fallback=false），请先启用。")
            return

        qr_dir = (self.data_dir or Path(tempfile.gettempdir())) / "tmp"
        qr_dir.mkdir(parents=True, exist_ok=True)
        qr_path = qr_dir / f"dm_login_qr_{id(event)}.png"

        try:
            qr_res = await self.shared_browser.capture_login_qr(qr_path)
        except CaptchaError as exc:
            await self.store.open_circuit(
                CIRCUIT_BROWSER_CAPTCHA,
                str(exc),
                cooldown_seconds=self.proactive_config.captcha_cooldown_s,
            )
            qr_path.unlink(missing_ok=True)
            yield event.plain_result(
                f"抖音登录页触发安全验证，已中止并记录熔断（绝不自动绕过验证码）：{exc}\n"
                "提示：可使用浏览器登录后通过 /douyin dm_cookie 导入 Cookie。"
            )
            return
        except Exception as exc:
            qr_path.unlink(missing_ok=True)
            yield event.plain_result(f"获取抖音登录二维码失败：{exc}")
            return

        if qr_res.ok and not qr_res.qr_path:
            qr_path.unlink(missing_ok=True)
            yield event.plain_result("当前共享浏览器已处于登录状态，无需重复扫码。")
            return

        if not qr_res.ok or not qr_path.is_file():
            qr_path.unlink(missing_ok=True)
            yield event.plain_result(f"未能截取登录二维码：{qr_res.reason or '未知原因'}")
            return

        # Send QR screenshot directly to admin, then immediately delete temp PNG
        try:
            timeout_s = self.watch_config.dm_login_timeout_s
            await event.send(
                MessageChain(
                    [
                        Plain(
                            f"请在 60 秒内使用【专用小号】抖音 App 扫码登录（请勿使用主号；最长等待 {timeout_s} 秒）："
                        ),
                        Image.fromFileSystem(str(qr_path)),
                    ]
                )
            )
        finally:
            qr_path.unlink(missing_ok=True)

        login_res = await self.shared_browser.wait_for_login_session(
            timeout_s=self.watch_config.dm_login_timeout_s
        )
        if login_res.ok:
            if self.dm_client is not None:
                try:
                    await self.dm_client.ensure_chat_ready()
                except Exception as exc:
                    logger.debug("Post-login ensure_chat_ready warning: %s", exc)
            nick_hint = redact_identifier(login_res.self_nickname) or "已验证"
            yield event.plain_result(f"抖音私信登录成功！共享浏览器已就绪（账号：{nick_hint}）。")
        else:
            yield event.plain_result(
                f"抖音扫码登录未完成（{login_res.reason}）。如二维码已过期可重试 /douyin dm_login，或改用 /douyin dm_cookie 导入。"
            )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @douyin.command("dm_cookie")
    async def cmd_dm_cookie(self, event: AstrMessageEvent, cookie_str: str = ""):
        """[管理员] 导入 DevTools JSON 或 k=v; 格式抖音 Cookie 到共享浏览器（不回显敏感值）。"""
        if not _is_event_admin(event):
            yield event.plain_result("仅管理员可执行 /douyin dm_cookie 指令。")
            return
        await self._ensure_initialized()
        assert self.shared_browser is not None

        raw_cookie = _extract_command_tail(event, ("dm_cookie",), fallback=cookie_str)
        if not raw_cookie:
            yield event.plain_result(
                "用法：/douyin dm_cookie <DevTools JSON 数组或 k=v; 格式 Cookie 字符串>（请在私聊中发送，勿在群聊粘贴）。"
            )
            return

        try:
            res = await self.shared_browser.import_cookies(raw_cookie)
        except Exception as exc:
            yield event.plain_result(f"导入 Cookie 失败：{type(exc).__name__}")
            return

        if res.ok:
            if self.dm_client is not None:
                try:
                    await self.dm_client.ensure_chat_ready()
                except Exception as exc:
                    logger.debug("Post-cookie ensure_chat_ready warning: %s", exc)
            yield event.plain_result("抖音 Cookie 导入成功并已核验有效登录态（sessionid 已确认，未回显敏感值）。")
        else:
            yield event.plain_result(f"Cookie 导入未生效（{res.reason}），请确认包含非空 sessionid。")

    @douyin.command("dm_status")
    async def cmd_dm_status(self, event: AstrMessageEvent):
        """查看抖音私信登录态、白名单会话、共享浏览器与双端分享矩阵配置。"""
        await self._ensure_initialized()
        try:
            report = await self._build_dm_status_report()
            yield event.plain_result(report)
        except Exception as exc:
            logger.warning("[%s] /douyin dm_status failed: %s", PLUGIN_NAME, exc)
            yield event.plain_result(f"获取抖音私信状态失败：{exc}")

    @douyin.command("selftest")
    async def cmd_selftest(self, event: AstrMessageEvent):
        """运行全链路非破坏性诊断自检。"""
        await self._ensure_initialized()
        try:
            report = await self._run_selftest_report()
            yield event.plain_result(report)
        except Exception as exc:
            logger.warning("[%s] /douyin selftest failed: %s", PLUGIN_NAME, exc)
            yield event.plain_result(f"自检执行异常：{exc}")

    @douyin.command("status")
    async def cmd_status(self, event: AstrMessageEvent):
        """查看每日计数、熔断器与陪伴联动状态。"""
        await self._ensure_initialized()
        try:
            report = await self._build_status_report()
            yield event.plain_result(report)
        except Exception as exc:
            logger.warning("[%s] /douyin status failed: %s", PLUGIN_NAME, exc)
            yield event.plain_result(f"获取状态失败：{exc}")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @douyin.command("reset_breaker")
    async def cmd_reset_breaker(self, event: AstrMessageEvent):
        """[管理员] 人工验证后清除验证码/登录墙熔断冷却。"""
        if not _is_event_admin(event):
            yield event.plain_result("仅管理员可执行 /douyin reset_breaker 指令。")
            return
        await self._ensure_initialized()
        assert self.store is not None

        open_before = await self.store.list_open_circuits()
        keys_to_clear = {CIRCUIT_BROWSER_CAPTCHA, CIRCUIT_BROWSER_LOGIN_WALL}
        for item in open_before:
            keys_to_clear.add(str(item["key"]))
        for key in keys_to_clear:
            await self.store.reset_circuit(key)
        if self.shared_browser is not None:
            self.shared_browser.clear_captcha()
        yield event.plain_result(
            f"已重置熔断器（清除前活跃项：{len(open_before)} 个，已清除共享浏览器验证码标记）。请确保已人工完成相关验证后再恢复浏览。"
        )
