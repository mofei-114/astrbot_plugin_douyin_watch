"""AstrBot native platform adapter for Douyin DM (@register_platform_adapter("douyin")).

Shares the plugin's single persistent SharedBrowserManager + DouyinDmClient (zero duplicate
Edge processes) and implements all AstrBot 4.29.4 and private_companion v7.5.2 contracts:
- Exact 3-arg Platform.__init__(platform_config, platform_settings, event_queue)
- support_streaming_message=False + send_streaming chunk collection fallback
- support_proactive_message=True + send_by_session with 1.2-2.8s multi-bubble pacing
- get_client() returning persistent DouyinClientHandle(is_shutting_down, is_closed()) when
  logged in & healthy, or None when stopped/unlogged/captcha-tripped
- Inbound DouyinMessageEvent carries BOTH event.bot = client AND event.adapter = self
- Inbound shared video/note cards inject canonical Douyin URLs so reactive.py automatically
  watches them via HttpFastTransport + 4-tier VideoUnderstandingEngine
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import tempfile
import time
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any

from ..models import DmMessage, WatchConfig
from ..transport.base import CaptchaError, DouyinTransportError, LoginWallError
from ..transport.shared_browser import SharedBrowserManager
from .client import DouyinDmClient, chunk_dm_text
from .imapi_proto import sniff_image_ext

logger = logging.getLogger("astrbot_plugin_douyin_watch.dm.adapter")

try:
    from astrbot.api.message_components import Image, Plain
    from astrbot.api.platform import (
        AstrBotMessage,
        AstrMessageEvent,
        MessageMember,
        MessageType,
        Platform,
        PlatformMetadata,
        register_platform_adapter,
    )
    from astrbot.core.message.message_event_result import MessageChain
    from astrbot.core.platform.platform import PlatformStatus
    from astrbot.core.platform.register import platform_cls_map

    _HAS_ASTRBOT = True
except ImportError:  # pragma: no cover - isolated test env without astrbot installed
    _HAS_ASTRBOT = False
    platform_cls_map = {}  # type: ignore[assignment]

    class PlatformStatus:  # type: ignore[no-redef]
        PENDING = "pending"
        RUNNING = "running"
        ERROR = "error"
        STOPPED = "stopped"

    class MessageType:  # type: ignore[no-redef]
        FRIEND_MESSAGE = "FriendMessage"
        GROUP_MESSAGE = "GroupMessage"

    class MessageMember:  # type: ignore[no-redef]
        def __init__(self, user_id: str, nickname: str = "") -> None:
            self.user_id = user_id
            self.nickname = nickname

    class Plain:  # type: ignore[no-redef]
        type = "Plain"

        def __init__(self, text: str) -> None:
            self.text = text

    class Image:  # type: ignore[no-redef]
        type = "Image"

        def __init__(self, file: str = "", path: str = "") -> None:
            self.file = file
            self.path = path
            self.url = ""

        @staticmethod
        def fromFileSystem(path: str) -> Image:
            return Image(file=Path(path).resolve(strict=False).as_uri(), path=str(Path(path)))

        @staticmethod
        def fromBytes(data: bytes) -> Image:
            return Image(file="base64://" + base64.b64encode(data).decode("ascii"))

    class MessageChain:  # type: ignore[no-redef]
        def __init__(self, chain: list[Any] | None = None) -> None:
            self.chain = list(chain or [])

    class AstrBotMessage:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.type: Any = MessageType.FRIEND_MESSAGE
            self.self_id: str = ""
            self.session_id: str = ""
            self.message_id: str = ""
            self.sender: Any = None
            self.message: list[Any] = []
            self.message_str: str = ""
            self.raw_message: Any = None
            self.group_id: str = ""

    class PlatformMetadata:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    class AstrMessageEvent:  # type: ignore[no-redef]
        def __init__(
            self,
            message_str: str,
            message_obj: AstrBotMessage,
            platform_meta: PlatformMetadata,
            session_id: str,
        ) -> None:
            self.message_str = message_str
            self.message_obj = message_obj
            self.platform_meta = platform_meta
            self.session_id = session_id
            self.session = type("_Session", (), {"session_id": session_id, "platform_id": platform_meta.id})()
            self.unified_msg_origin = f"{platform_meta.id}:FriendMessage:{session_id}"
            self._has_send_oper = False

        async def send(self, message: MessageChain) -> None:
            self._has_send_oper = True

        async def send_streaming(
            self, generator: AsyncGenerator[MessageChain, None], use_fallback: bool = False
        ) -> None:
            self._has_send_oper = True

    class Platform:  # type: ignore[no-redef]
        def __init__(self, config: dict[str, Any], event_queue: asyncio.Queue[Any]) -> None:
            self.config = config
            self._event_queue = event_queue
            self._status: Any = PlatformStatus.PENDING

        @property
        def status(self) -> Any:
            return self._status

        @status.setter
        def status(self, value: Any) -> None:
            self._status = value

        def commit_event(self, event: Any) -> None:
            self._event_queue.put_nowait(event)

    def register_platform_adapter(*_args: Any, **_kwargs: Any):  # type: ignore[no-redef]
        def _decorator(cls: type) -> type:
            return cls

        return _decorator


# ---------------------------------------------------------------------------
# Module-Level Shared Runtime Registry (Plugin <-> Platform Adapter)
# ---------------------------------------------------------------------------

_SHARED_BROWSER: SharedBrowserManager | None = None
_SHARED_DM_CLIENT: DouyinDmClient | None = None
_SHARED_WATCH_CONFIG: WatchConfig | None = None
_SHARED_TEMP_DIR: Path | None = None
_SHARED_PEER_MAP_PATH: Path | None = None
_ACTIVE_ADAPTER: DouyinPlatformAdapter | None = None


def bind_shared_runtime(
    manager: SharedBrowserManager,
    dm_client: DouyinDmClient,
    *,
    watch_config: WatchConfig | None = None,
    temp_dir: str | Path | None = None,
    peer_map_path: str | Path | None = None,
) -> None:
    """Bind the plugin's single SharedBrowserManager & DouyinDmClient for the platform adapter."""
    global _SHARED_BROWSER, _SHARED_DM_CLIENT, _SHARED_WATCH_CONFIG, _SHARED_TEMP_DIR, _SHARED_PEER_MAP_PATH
    _SHARED_BROWSER = manager
    _SHARED_DM_CLIENT = dm_client
    _SHARED_WATCH_CONFIG = watch_config
    _SHARED_TEMP_DIR = Path(temp_dir) if temp_dir else None
    _SHARED_PEER_MAP_PATH = Path(peer_map_path) if peer_map_path else None
    if _ACTIVE_ADAPTER is not None:
        _ACTIVE_ADAPTER.attach_shared_runtime(
            manager,
            dm_client,
            watch_config=watch_config,
            temp_dir=_SHARED_TEMP_DIR,
            peer_map_path=_SHARED_PEER_MAP_PATH,
        )


def unbind_shared_runtime() -> None:
    """Clear shared runtime references during plugin unload/terminate."""
    global _SHARED_BROWSER, _SHARED_DM_CLIENT, _SHARED_WATCH_CONFIG, _SHARED_TEMP_DIR, _SHARED_PEER_MAP_PATH
    _SHARED_BROWSER = None
    _SHARED_DM_CLIENT = None
    _SHARED_WATCH_CONFIG = None
    _SHARED_TEMP_DIR = None
    _SHARED_PEER_MAP_PATH = None


def get_active_douyin_adapter() -> DouyinPlatformAdapter | None:
    """Return the currently running DouyinPlatformAdapter instance, if any."""
    return _ACTIVE_ADAPTER


# ---------------------------------------------------------------------------
# Client Handle & Message Event (private_companion v7.5.2 Liveness Contract)
# ---------------------------------------------------------------------------


class DouyinClientHandle:
    """Persistent client handle exposed by DouyinPlatformAdapter.get_client().

    Satisfies private_companion v7.5.2 native.py:239-310:
    - `platform_client_matches(platform, client)` checks `platform.get_client() is client`
    - `native_client_connected(platform, account_id, client)` checks `is_shutting_down` & `is_closed()`
    """

    def __init__(self, adapter: DouyinPlatformAdapter) -> None:
        self._adapter = adapter

    @property
    def is_shutting_down(self) -> bool:
        return self._adapter._is_shutting_down()

    def is_closed(self) -> bool:
        return not self._adapter.is_client_healthy()


class DouyinMessageEvent(AstrMessageEvent):
    """Inbound Douyin DM message event carrying `event.bot` and `event.adapter`."""

    def __init__(
        self,
        message_str: str,
        message_obj: AstrBotMessage,
        platform_meta: PlatformMetadata,
        session_id: str,
        *,
        adapter: DouyinPlatformAdapter,
        client: DouyinClientHandle | None,
        friend_name: str = "",
    ) -> None:
        super().__init__(message_str, message_obj, platform_meta, session_id)
        self.adapter = adapter
        self.bot = client
        self.friend_name = friend_name

    async def send(self, message: MessageChain) -> None:
        if message is not None and getattr(message, "chain", None):
            await self.adapter.send_by_session(self.session, message)
        await super().send(message)

    async def send_streaming(
        self,
        generator: AsyncGenerator[MessageChain, None],
        use_fallback: bool = False,
    ) -> None:
        """Collect streaming LLM chunks and deliver as clean Douyin DM bubbles."""
        text_parts: list[str] = []
        extra_components: list[Any] = []
        async for chunk in generator:
            for comp in getattr(chunk, "chain", ()) or ():
                if _is_plain_component(comp):
                    t = str(getattr(comp, "text", "") or "")
                    if t:
                        text_parts.append(t)
                elif _is_image_component(comp):
                    extra_components.append(comp)

        merged_chain: list[Any] = []
        merged_text = "".join(text_parts).strip()
        if merged_text:
            merged_chain.append(Plain(merged_text))
        merged_chain.extend(extra_components)

        if merged_chain:
            await self.send(MessageChain(merged_chain))
        else:
            await super().send_streaming(generator, use_fallback=use_fallback)


# ---------------------------------------------------------------------------
# Pure Helpers for Inbound & Outbound Message Conversion
# ---------------------------------------------------------------------------


def _component_type_name(comp: Any) -> str:
    raw_type = getattr(comp, "type", "")
    if hasattr(raw_type, "value"):
        raw_type = raw_type.value
    name = str(raw_type or type(comp).__name__).strip().lower()
    return name


def _is_plain_component(comp: Any) -> bool:
    return _component_type_name(comp) in ("plain", "text")


def _is_image_component(comp: Any) -> bool:
    return _component_type_name(comp) == "image"


def _is_droppable_component(comp: Any) -> bool:
    return _component_type_name(comp) in ("record", "poke", "at", "atall", "reply")


async def _extract_image_payload(comp: Any) -> bytes | Path | None:
    """Resolve an AstrBot Image component into raw bytes or a local file Path."""
    # 1. Explicit local path attribute
    path_attr = getattr(comp, "path", None)
    if isinstance(path_attr, str) and path_attr.strip():
        p = Path(path_attr.strip())
        if p.is_file():
            return p

    # 2. Direct base64:// or file:// in file/url attribute
    file_attr = str(getattr(comp, "file", "") or getattr(comp, "url", "") or "").strip()
    if file_attr.startswith("base64://"):
        try:
            return base64.b64decode(file_attr[len("base64://") :])
        except Exception:
            pass
    if file_attr.startswith("file://"):
        from urllib.parse import unquote, urlparse

        parsed = urlparse(file_attr)
        p_str = unquote(parsed.path)
        if len(p_str) >= 3 and p_str[0] == "/" and p_str[2] == ":":
            p_str = p_str[1:]
        p = Path(p_str)
        if p.is_file():
            return p
    elif file_attr and not file_attr.startswith(("http://", "https://")):
        p = Path(file_attr)
        if p.is_file():
            return p

    # 3. AstrBot native async converters (handles remote URLs & cached media)
    conv_b64 = getattr(comp, "convert_to_base64", None)
    if callable(conv_b64):
        try:
            b64_str = await conv_b64()
            if isinstance(b64_str, str) and b64_str:
                return base64.b64decode(b64_str)
        except Exception as exc:
            logger.debug("Image.convert_to_base64 failed: %s", exc)

    conv_path = getattr(comp, "convert_to_file_path", None)
    if callable(conv_path):
        try:
            local = await conv_path()
            if local and Path(local).is_file():
                return Path(local)
        except Exception as exc:
            logger.debug("Image.convert_to_file_path failed: %s", exc)

    return None


def _unpack_image_entry(item: Any) -> tuple[bytes, str] | None:
    """Unpack either `(bytes, ext)` tuples (from DmClient) or bare `bytes` safely."""
    if isinstance(item, (tuple, list)) and len(item) >= 1:
        raw_head = item[0]
        if isinstance(raw_head, (bytes, bytearray, memoryview)):
            raw = bytes(raw_head)
            if not raw:
                return None
            ext = str(item[1]).strip() if len(item) >= 2 and item[1] else ""
            if not ext:
                ext = sniff_image_ext(raw)
            elif not ext.startswith("."):
                ext = "." + ext
            return raw, ext
        return None
    if isinstance(item, (bytes, bytearray, memoryview)):
        raw = bytes(item)
        if not raw:
            return None
        return raw, sniff_image_ext(raw)
    return None


def extract_peer_uid_from_conv_id(conv_id: str, self_uid: str) -> str:
    """Extract the peer UID from a 1:1 Douyin conv_id (`0:1:<uid1>:<uid2>`) given self_uid."""
    parts = str(conv_id or "").strip().split(":")
    me = str(self_uid or "").strip()
    if len(parts) != 4 or parts[0] != "0" or parts[1] != "1" or not me:
        return ""
    u1, u2 = parts[2].strip(), parts[3].strip()
    if u1 == me and u2 and u2 != me:
        return u2
    if u2 == me and u1 and u1 != me:
        return u1
    return ""


def build_astrbot_message_from_dm(
    msg: DmMessage,
    *,
    friend_name: str,
    self_id: str,
    inbound_image_dir: Path | None = None,
) -> AstrBotMessage:
    """Convert an inbound DmMessage into an AstrBotMessage.

    For shared video/note cards (`shared_aweme_id`), synthesizes the canonical Douyin URL
    into both `Plain(...)` and `message_str` so `reactive.py` watches it automatically!
    """
    abm = AstrBotMessage()
    abm.type = MessageType.FRIEND_MESSAGE
    abm.self_id = str(self_id or "douyin")
    peer_id = str(msg.sender_uid or friend_name).strip()
    peer_nick = str(msg.sender_nickname or friend_name or peer_id).strip()
    abm.session_id = peer_id
    abm.message_id = str(msg.server_id or int(time.time() * 1000))
    abm.sender = MessageMember(user_id=peer_id, nickname=peer_nick)
    abm.raw_message = msg
    abm.group_id = ""

    text_chunks: list[str] = []
    components: list[Any] = []

    if msg.quoted is not None and msg.quoted.text:
        q_who = msg.quoted.nickname or "上一条"
        text_chunks.append(f"[引用 {q_who}: {msg.quoted.text[:80]}]")

    if msg.shared_aweme_id:
        kind_label = "抖音图文" if msg.shared_media_hint == "note" else "抖音视频"
        url = msg.shared_canonical_url
        meta_bits: list[str] = []
        if msg.shared_author:
            meta_bits.append(f"@{msg.shared_author}")
        if msg.shared_title:
            meta_bits.append(msg.shared_title[:120])
        meta_str = " ".join(meta_bits).strip()
        card_line = (
            f"[转发{kind_label}] {meta_str} {url}".strip()
            if meta_str
            else f"[转发{kind_label}] {url}"
        )
        text_chunks.append(card_line)

    # Avoid duplicating the synthesized card line when imapi_proto already populated msg.text with the URL
    if msg.text:
        cleaned_text = msg.text.strip()
        if not (
            msg.shared_aweme_id
            and msg.shared_canonical_url
            and msg.shared_canonical_url in cleaned_text
        ):
            text_chunks.append(cleaned_text)

    # Attach decrypted inbound images (supporting both `(bytes, ext)` tuples and bare `bytes`)
    saved_paths: list[Path] = [Path(p) for p in msg.image_paths if Path(p).is_file()]
    if msg.image_bytes_list and inbound_image_dir is not None:
        inbound_image_dir.mkdir(parents=True, exist_ok=True)
        for idx, entry in enumerate(msg.image_bytes_list, start=1):
            unpacked = _unpack_image_entry(entry)
            if unpacked is None:
                continue
            raw_bytes, ext = unpacked
            dst = inbound_image_dir / f"dm_{msg.server_id}_{idx:02d}{ext}"
            try:
                dst.write_bytes(raw_bytes)
                saved_paths.append(dst)
            except OSError:
                continue
    elif msg.image_bytes_list:
        for entry in msg.image_bytes_list:
            unpacked = _unpack_image_entry(entry)
            if unpacked is not None:
                components.append(Image.fromBytes(unpacked[0]))

    for img_path in saved_paths:
        components.append(Image.fromFileSystem(str(img_path)))

    if msg.voice_url and not text_chunks:
        dur_s = round(msg.voice_duration_ms / 1000.0, 1) if msg.voice_duration_ms else 0.0
        suffix = f"（{dur_s}秒）" if dur_s > 0 else ""
        text_chunks.append(f"[收到一条抖音语音消息{suffix}]")

    merged_text = "\n".join(chunk for chunk in text_chunks if chunk).strip()
    if merged_text:
        components.insert(0, Plain(merged_text))

    abm.message = components
    abm.message_str = merged_text
    return abm


def merge_burst_dm_messages(messages: list[DmMessage]) -> list[DmMessage]:
    """Merge consecutive plain-text messages from the same sender inside a single poll burst."""
    if len(messages) <= 1:
        return list(messages)

    merged: list[DmMessage] = []
    for msg in messages:
        is_plain_only = (
            bool(msg.text)
            and not msg.shared_aweme_id
            and not msg.image_bytes_list
            and not msg.image_paths
            and not msg.voice_url
            and msg.quoted is None
        )
        if merged and is_plain_only:
            prev = merged[-1]
            prev_plain_only = (
                bool(prev.text)
                and not prev.shared_aweme_id
                and not prev.image_bytes_list
                and not prev.image_paths
                and not prev.voice_url
                and prev.quoted is None
            )
            if prev_plain_only and prev.sender_uid == msg.sender_uid and prev.conv_id == msg.conv_id:
                prev.text = f"{prev.text}\n{msg.text}"
                prev.server_id = max(prev.server_id, msg.server_id)
                prev.created_at_ms = max(prev.created_at_ms, msg.created_at_ms)
                continue
        merged.append(msg)
    return merged


# ---------------------------------------------------------------------------
# DouyinPlatformAdapter
# ---------------------------------------------------------------------------

_DEFAULT_PLATFORM_CONFIG_TMPL: dict[str, Any] = {
    "id": "douyin_main",
    "type": "douyin",
    "enable": False,
    "watched_conversations": [],
    "active_poll_seconds": 4,
    "idle_poll_seconds": 18,
    "burst_merge_seconds": 1.0,
}

_PLATFORM_CONFIG_METADATA: dict[str, Any] = {
    "watched_conversations": {
        "description": "私信白名单好友昵称",
        "hint": "留空则继承抖音观看插件配置中的 dm.watched_conversations；仅监听互关白名单好友。",
        "type": "list",
        "items": {"type": "string"},
        "default": [],
    },
    "active_poll_seconds": {
        "description": "活跃聊天轮询间隔（秒）",
        "hint": "收到或发送私信后 60 秒内的快速轮询间隔。",
        "type": "int",
        "default": 4,
    },
    "idle_poll_seconds": {
        "description": "静默空闲轮询间隔（秒）",
        "hint": "无活跃对话时自动降频后的轮询间隔。",
        "type": "int",
        "default": 18,
    },
    "burst_merge_seconds": {
        "description": "连续短消息合并窗口（秒）",
        "hint": "同一轮或短时间内连续发来的多条纯文本消息合并为一条处理。",
        "type": "float",
        "default": 1.0,
    },
}


def _safe_register_douyin_adapter(cls: type) -> type:
    """Register `douyin` adapter on AstrBot while remaining idempotent on repeated test imports."""
    if not _HAS_ASTRBOT:
        return cls
    existing = platform_cls_map.get("douyin")
    if existing is not None and existing.__name__ == cls.__name__:
        return cls
    return register_platform_adapter(
        "douyin",
        "抖音私信（共享浏览器 imapi 传输）",
        default_config_tmpl=dict(_DEFAULT_PLATFORM_CONFIG_TMPL),
        adapter_display_name="抖音私信",
        support_streaming_message=False,
        config_metadata=dict(_PLATFORM_CONFIG_METADATA),
    )(cls)


@_safe_register_douyin_adapter
class DouyinPlatformAdapter(Platform):
    """Native AstrBot Platform adapter for two-way Douyin DM over SharedBrowserManager."""

    def __init__(
        self,
        platform_config: dict[str, Any],
        platform_settings: dict[str, Any],
        event_queue: asyncio.Queue[Any],
    ) -> None:
        super().__init__(platform_config, event_queue)
        self.platform_settings = platform_settings or {}
        self.appid: str = str(self.config.get("id") or "douyin").strip() or "douyin"
        self.app_id: str = self.appid
        self._stop_event = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._shutting_down = False
        self._last_activity_mono: float = 0.0
        self._last_send_mono: float = 0.0
        self._poll_state: str = "init"
        self._last_error_text: str = ""

        # Persistent client handle identity required by private_companion native.py:239-243
        self._client_handle = DouyinClientHandle(self)

        # Conversation high-water marks & peer_uid <-> friend_name routing table
        self._high_water_server_ids: dict[str, int] = {}
        self._bootstrapped_convs: set[str] = set()
        self._peer_to_friend: dict[str, str] = {}
        self._friend_to_peer: dict[str, str] = {}
        self._cold_start_login_probed: bool = False

        # Runtime references bound from DouyinWatchPlugin
        self._shared_browser: SharedBrowserManager | None = _SHARED_BROWSER
        self._dm_client: DouyinDmClient | None = _SHARED_DM_CLIENT
        self._watch_config: WatchConfig | None = _SHARED_WATCH_CONFIG
        self._temp_dir: Path | None = _SHARED_TEMP_DIR
        self._peer_map_path: Path | None = _SHARED_PEER_MAP_PATH
        self._load_peer_map()

        global _ACTIVE_ADAPTER
        _ACTIVE_ADAPTER = self

    def attach_shared_runtime(
        self,
        manager: SharedBrowserManager,
        dm_client: DouyinDmClient,
        *,
        watch_config: WatchConfig | None = None,
        temp_dir: Path | None = None,
        peer_map_path: Path | None = None,
    ) -> None:
        self._shared_browser = manager
        self._dm_client = dm_client
        self._cold_start_login_probed = False
        if watch_config is not None:
            self._watch_config = watch_config
        if temp_dir is not None:
            self._temp_dir = temp_dir
        if peer_map_path is not None:
            self._peer_map_path = Path(peer_map_path)
            self._load_peer_map()

    def meta(self) -> PlatformMetadata:
        return PlatformMetadata(
            name="douyin",
            description="抖音私信（共享浏览器 imapi 传输）",
            id=str(self.config.get("id") or "douyin_main"),
            adapter_display_name="抖音私信",
            support_streaming_message=False,
            support_proactive_message=True,
        )

    def _is_shutting_down(self) -> bool:
        if self._shutting_down or self._stop_event.is_set():
            return True
        if self._shared_browser is not None and self._shared_browser.is_shutting_down:
            return True
        return False

    def is_client_healthy(self) -> bool:
        """True iff shared browser & DM client are bound, logged in, not stopped, and not captcha-blocked."""
        if self._is_shutting_down():
            return False
        mgr = self._shared_browser
        if mgr is None or self._dm_client is None:
            return False
        if mgr.is_closed() or not mgr.is_logged_in or mgr.captcha_tripped:
            return False
        return True

    def get_client(self) -> DouyinClientHandle | None:
        """Return persistent client handle when logged in & healthy; None otherwise."""
        if not self.is_client_healthy():
            return None
        return self._client_handle

    def get_watched_conversations(self) -> list[str]:
        raw = self.config.get("watched_conversations")
        if isinstance(raw, (list, tuple)):
            cleaned = [str(x).strip() for x in raw if str(x).strip()]
            if cleaned:
                return cleaned
        if self._watch_config is not None and self._watch_config.dm_watched_conversations:
            return [str(x).strip() for x in self._watch_config.dm_watched_conversations if str(x).strip()]
        return []

    def _active_poll_interval(self) -> float:
        raw = self.config.get("active_poll_seconds")
        if raw is not None:
            try:
                return max(2.0, float(raw))
            except (TypeError, ValueError):
                pass
        if self._watch_config is not None:
            return max(2.0, float(self._watch_config.dm_active_poll_seconds))
        return 4.0

    def _idle_poll_interval(self) -> float:
        raw = self.config.get("idle_poll_seconds")
        if raw is not None:
            try:
                return max(5.0, float(raw))
            except (TypeError, ValueError):
                pass
        if self._watch_config is not None:
            return max(5.0, float(self._watch_config.dm_idle_poll_seconds))
        return 18.0

    def _bubble_delay_bounds(self) -> tuple[float, float]:
        lo = 1.2
        hi = 2.8
        if self._watch_config is not None:
            lo = max(0.0, float(self._watch_config.dm_inter_bubble_delay_min_s))
            hi = max(lo, float(self._watch_config.dm_inter_bubble_delay_max_s))
        return lo, hi

    def _load_peer_map(self) -> None:
        path = self._peer_map_path
        if path is None or not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        raw_map = data.get("peer_to_friend") if isinstance(data, Mapping) else None
        if not isinstance(raw_map, Mapping):
            return
        for peer_id, friend_name in raw_map.items():
            p = str(peer_id or "").strip()
            f = str(friend_name or "").strip()
            if p and f:
                self._peer_to_friend[p] = f
                self._friend_to_peer[f] = p

    def _save_peer_map(self) -> None:
        path = self._peer_map_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(
                {"peer_to_friend": dict(self._peer_to_friend)},
                ensure_ascii=False,
                indent=2,
            )
            path.write_text(payload, encoding="utf-8")
        except OSError as exc:
            logger.debug("Failed to persist dm_peer_map.json: %s", exc)

    def register_peer_mapping(self, peer_id: str, friend_name: str) -> None:
        p = str(peer_id or "").strip()
        f = str(friend_name or "").strip()
        if p and f:
            changed = self._peer_to_friend.get(p) != f
            self._peer_to_friend[p] = f
            self._friend_to_peer[f] = p
            if changed:
                self._save_peer_map()

    def _learn_peer_from_conv_cache(self, dm_client: Any, friend_name: str) -> None:
        conv_cache = getattr(dm_client, "conv_cache", None)
        if not isinstance(conv_cache, Mapping):
            return
        entry = conv_cache.get(friend_name)
        if isinstance(entry, (tuple, list)) and entry:
            conv_id = str(entry[0] or "")
            self_uid = str(getattr(dm_client, "self_uid", "") or "")
            peer_uid = extract_peer_uid_from_conv_id(conv_id, self_uid)
            if peer_uid:
                self.register_peer_mapping(peer_uid, friend_name)

    def resolve_friend_for_session(self, session_id: str) -> str:
        sid = str(session_id or "").strip()
        if not sid:
            return ""
        if sid in self._peer_to_friend:
            return self._peer_to_friend[sid]
        watched = self.get_watched_conversations()
        if sid in watched:
            return sid
        if len(watched) == 1:
            return watched[0]
        # Never pass an unmapped numeric peer UID into DOM title lookup when multiple friends exist
        if sid.isdigit():
            return ""
        return sid

    def _inbound_image_dir(self) -> Path:
        base = self._temp_dir or (Path(tempfile.gettempdir()) / "astrbot_plugin_douyin_watch")
        return base / "dm_inbound"

    async def poll_once(self) -> int:
        """Execute one polling sweep over whitelisted conversations. Returns committed event count."""
        mgr = self._shared_browser
        dm_client = self._dm_client
        if mgr is None or dm_client is None:
            self._poll_state = "waiting_runtime"
            return 0

        if mgr.captcha_tripped:
            self._poll_state = "captcha_paused"
            return 0

        watched = self.get_watched_conversations()
        if not watched:
            self._poll_state = "no_watched_conversations"
            return 0

        if not mgr.is_logged_in:
            launch_cold = not self._cold_start_login_probed
            self._cold_start_login_probed = True
            try:
                logged = await mgr.check_login_session(launch_if_needed=launch_cold)
            except TypeError:
                logged = await mgr.check_login_session()
            if not logged:
                self._poll_state = "waiting_login"
                return 0
            self._cold_start_login_probed = False

        if not dm_client.is_ready:
            await dm_client.ensure_chat_ready()

        committed = 0
        for friend_name in watched:
            if self._is_shutting_down():
                break
            since_id = self._high_water_server_ids.get(friend_name, 0)
            messages = await dm_client.poll_conversation(
                friend_name,
                since_server_id=since_id,
                decrypt_images=True,
            )

            # Learn peer_uid from conv_cache (`0:1:<uid1>:<uid2>`) even if messages is empty!
            self._learn_peer_from_conv_cache(dm_client, friend_name)

            # First poll after boot establishes high-water mark without replaying old history
            if friend_name not in self._bootstrapped_convs:
                self._bootstrapped_convs.add(friend_name)
                if messages:
                    latest_id = max(m.server_id for m in messages)
                    self._high_water_server_ids[friend_name] = latest_id
                    for m in reversed(messages):
                        if m.sender_uid:
                            self.register_peer_mapping(m.sender_uid, friend_name)
                            break
                continue

            if not messages:
                continue

            max_id = max(m.server_id for m in messages)
            if max_id > since_id:
                self._high_water_server_ids[friend_name] = max_id

            merged_msgs = merge_burst_dm_messages(messages)
            for dm_msg in merged_msgs:
                if dm_msg.sender_uid:
                    self.register_peer_mapping(dm_msg.sender_uid, friend_name)
                abm = build_astrbot_message_from_dm(
                    dm_msg,
                    friend_name=friend_name,
                    self_id=dm_client.self_uid or self.meta().id,
                    inbound_image_dir=self._inbound_image_dir(),
                )
                event = DouyinMessageEvent(
                    message_str=abm.message_str,
                    message_obj=abm,
                    platform_meta=self.meta(),
                    session_id=abm.session_id,
                    adapter=self,
                    client=self.get_client(),
                    friend_name=friend_name,
                )
                self.commit_event(event)
                self._last_activity_mono = time.monotonic()
                committed += 1

        self._poll_state = "active" if self._is_active_chat() else "idle"
        self._last_error_text = ""
        return committed

    def _is_active_chat(self) -> bool:
        return self._last_activity_mono > 0 and (time.monotonic() - self._last_activity_mono) <= 60.0

    def _next_poll_delay(self) -> float:
        if self._poll_state in ("waiting_runtime", "waiting_login", "no_watched_conversations"):
            return min(8.0, self._idle_poll_interval())
        if self._poll_state == "captcha_paused":
            return max(30.0, self._idle_poll_interval())
        return self._active_poll_interval() if self._is_active_chat() else self._idle_poll_interval()

    async def run(self) -> None:
        """Long-running adaptive DM polling loop (never exits naturally while active)."""
        self._shutting_down = False
        self._stop_event.clear()
        self.status = PlatformStatus.RUNNING
        logger.info("DouyinPlatformAdapter[%s] started", self.meta().id)

        try:
            while not self._stop_event.is_set():
                if self._shared_browser is not None and self._shared_browser.is_logged_in:
                    self._shared_browser.set_dm_pinned(True)
                try:
                    await self.poll_once()
                except CaptchaError as exc:
                    self._poll_state = "captcha_paused"
                    self._last_error_text = str(exc)
                    if self._shared_browser is not None:
                        self._shared_browser.mark_captcha(str(exc))
                    logger.warning("Douyin DM paused due to CaptchaError: %s", exc)
                except LoginWallError as exc:
                    self._poll_state = "waiting_login"
                    self._last_error_text = str(exc)
                    logger.warning("Douyin DM session requires login: %s", exc)
                except asyncio.CancelledError:
                    raise
                except (DouyinTransportError, Exception) as exc:
                    self._last_error_text = str(exc)
                    logger.warning("Douyin DM poll iteration error: %s", exc)

                delay = self._next_poll_delay()
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                    break
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            raise
        finally:
            self._shutting_down = True
            self.status = PlatformStatus.STOPPED
            if self._shared_browser is not None:
                self._shared_browser.set_dm_pinned(False)
            logger.info("DouyinPlatformAdapter[%s] stopped", self.meta().id)

    async def terminate(self) -> None:
        """Gracefully stop the DM adapter loop without killing a still-needed shared browser."""
        self._shutting_down = True
        self._stop_event.set()
        self.status = PlatformStatus.STOPPED
        if self._shared_browser is not None:
            self._shared_browser.set_dm_pinned(False)
        global _ACTIVE_ADAPTER
        if _ACTIVE_ADAPTER is self:
            _ACTIVE_ADAPTER = None

    async def send_by_session(
        self,
        session: Any,
        message_chain: MessageChain,
    ) -> None:
        """Send outbound text/image bubbles to Douyin DM with multi-bubble pacing.

        Raises ``DouyinTransportError`` when unhealthy, target cannot be resolved, or
        delivery fails so callers (e.g. private_companion's AstrBotPlatformSender) never
        falsely mark an undelivered message as delivered.
        """
        dm_client = self._dm_client
        if dm_client is None or not self.is_client_healthy():
            raise DouyinTransportError("Douyin DM client is not logged in or healthy")

        session_id = str(getattr(session, "session_id", "") or "").strip()
        friend_name = self.resolve_friend_for_session(session_id)
        if not friend_name:
            raise DouyinTransportError(
                f"Cannot resolve Douyin target friend name for session_id={session_id!r}"
            )

        chain_items = list(getattr(message_chain, "chain", ()) or ())
        if not chain_items:
            return

        # Separate deliverable items (Plain/Image) from unsupported QQ-only items (Record/Poke/At)
        deliverables: list[tuple[str, Any]] = []
        pending_text: list[str] = []

        def _flush_text() -> None:
            if pending_text:
                joined = "".join(pending_text).strip()
                pending_text.clear()
                if joined:
                    for piece in chunk_dm_text(joined, max_chars=2000):
                        deliverables.append(("text", piece))

        for comp in chain_items:
            if _is_plain_component(comp):
                t = str(getattr(comp, "text", "") or "")
                if t:
                    pending_text.append(t)
            elif _is_image_component(comp):
                _flush_text()
                deliverables.append(("image", comp))
            elif _is_droppable_component(comp):
                # Gracefully drop Record / Poke / At / Reply on Douyin Web DM
                continue
            else:
                # Unknown component: only keep if it exposes explicit plain text
                fallback_txt = getattr(comp, "text", None)
                if isinstance(fallback_txt, str) and fallback_txt.strip():
                    pending_text.append(fallback_txt)

        _flush_text()
        if not deliverables:
            return

        lo_delay, hi_delay = self._bubble_delay_bounds()
        async with self._send_lock:
            for kind, item in deliverables:
                # Multi-bubble human pacing between consecutive outbound sends
                if self._last_send_mono > 0 and lo_delay > 0:
                    elapsed = time.monotonic() - self._last_send_mono
                    target_gap = random.uniform(lo_delay, hi_delay)
                    if elapsed < target_gap:
                        await asyncio.sleep(target_gap - elapsed)

                if kind == "text":
                    ok = await dm_client.send_text(friend_name, item)
                    if not ok:
                        raise DouyinTransportError(
                            f"Douyin DM text delivery failed for target {friend_name!r}"
                        )
                elif kind == "image":
                    payload = await _extract_image_payload(item)
                    if payload is None:
                        raise DouyinTransportError(
                            f"Douyin DM image payload could not be decoded for target {friend_name!r}"
                        )
                    ok = await dm_client.send_image(friend_name, payload)
                    if not ok:
                        raise DouyinTransportError(
                            f"Douyin DM image delivery failed for target {friend_name!r}"
                        )

                now_mono = time.monotonic()
                self._last_send_mono = now_mono
                self._last_activity_mono = now_mono

        if _HAS_ASTRBOT:
            try:
                await super().send_by_session(session, message_chain)
            except Exception:
                pass

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "platform_id": self.meta().id,
            "platform_name": self.meta().name,
            "status": getattr(self.status, "value", str(self.status)),
            "poll_state": self._poll_state,
            "client_healthy": self.is_client_healthy(),
            "watched_conversations": self.get_watched_conversations(),
            "active_poll_seconds": self._active_poll_interval(),
            "idle_poll_seconds": self._idle_poll_interval(),
            "mapped_peers_count": len(self._peer_to_friend),
            "last_error": self._last_error_text,
        }
