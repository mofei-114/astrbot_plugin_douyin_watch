"""Tests for Option B flexible cross-channel (QQ × Douyin) share matrix & zero dead schema keys."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

from douyin_watch.companion.bridge import CompanionBridge
from douyin_watch.companion.proactive import ProactiveBrowseOrchestrator, ProactiveConfig
from douyin_watch.companion.reactive import DouyinWatchService, ReactiveConfig
from douyin_watch.models import (
    DmShareCardResult,
    DouyinAuthor,
    DouyinMedia,
    DouyinStats,
    VideoDigest,
    WatchConfig,
)
from douyin_watch.store import WatchStore
from douyin_watch.transport.base import MediaTooLargeError
from tests.test_companion_bridge import (
    FakeAudienceRef,
    FakeCompanionAPI,
    FakeScopeKind,
    FakeScopeRef,
    FakeTargetContext,
    _install_fake_companion_modules,
    _sample_digest,
    _sample_media,
)

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


class _DualPlatformCompanionAPI(FakeCompanionAPI):
    """Fake private_companion hosting BOTH a QQ target (`default`) and a Douyin target (`douyin_main`)."""

    def __init__(self) -> None:
        super().__init__(targets=("1000123456", "888001"))

    def mobile_target_context(self, user_id: str) -> tuple[Any, Any, FakeTargetContext] | None:
        if user_id == "1000123456":
            scope = FakeScopeRef("inst-1", "default", FakeScopeKind.PRIVATE, user_id)
            ctx = FakeTargetContext(
                key=f"private:default:{user_id}",
                scope=scope,
                audience=FakeAudienceRef(scope=scope, recipients=(f"onebot-user:{user_id}",)),
                role_binding={"role": "girlfriend", "revision": 1},
            )
            return self.controller.session, self.application, ctx
        if user_id == "888001":
            scope = FakeScopeRef("inst-1", "douyin_main", FakeScopeKind.PRIVATE, user_id)
            ctx = FakeTargetContext(
                key=f"private:douyin_main:{user_id}",
                scope=scope,
                audience=FakeAudienceRef(scope=scope, recipients=(f"douyin-user:{user_id}",)),
                role_binding={"role": "girlfriend", "revision": 1},
            )
            return self.controller.session, self.application, ctx
        return None


class _FakeAstrBotContext:
    def __init__(self) -> None:
        self.sent_messages: list[tuple[str, Any]] = []

    def get_platform_inst(self, platform_id: str) -> Any:
        if platform_id == "default":
            return types.SimpleNamespace(
                meta=lambda: types.SimpleNamespace(name="aiocqhttp", id="default")
            )
        if platform_id == "douyin_main":
            return types.SimpleNamespace(
                meta=lambda: types.SimpleNamespace(name="douyin", id="douyin_main")
            )
        return None

    async def send_message(self, umo: str, chain: Any) -> bool:
        self.sent_messages.append((umo, chain))
        return True


class _FakeHttpForMedia:
    def __init__(self, *, oversize: bool = False) -> None:
        self.oversize = oversize
        self.downloaded_paths: list[Path] = []

    async def fetch_media(self, aweme_id: str, **_kwargs: Any) -> DouyinMedia:
        m = _sample_media(aweme_id)
        m.cover_url = "https://example.invalid/cover.jpg"
        return m

    async def download_video(self, _media: DouyinMedia, dst_path: Path, **_kwargs: Any) -> Path:
        if self.oversize:
            raise MediaTooLargeError("exceeded 40MB")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(b"\x00" * 4096)
        self.downloaded_paths.append(dst_path)
        return dst_path

    async def _stream_download_file(self, _url: str, dst_path: Path, **_kwargs: Any) -> Path:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(b"\xff\xd8\xff\xe0COVER")
        self.downloaded_paths.append(dst_path)
        return dst_path


class _FakeDmClientForShare:
    def __init__(self, *, card_ok: bool = True, card_error: str = "") -> None:
        self.card_ok = card_ok
        self.card_error = card_error
        self.card_calls: list[tuple[str, str]] = []
        self.text_calls: list[tuple[str, str]] = []

    async def share_video_card(self, aweme_id: str, target_friend_name: str) -> DmShareCardResult:
        self.card_calls.append((aweme_id, target_friend_name))
        return DmShareCardResult(
            ok=self.card_ok,
            aweme_id=aweme_id,
            target_friend=target_friend_name,
            error=self.card_error,
            fallback_recommended=not self.card_ok,
        )

    async def send_text(self, friend_name: str, text: str) -> bool:
        self.text_calls.append((friend_name, text))
        return True


async def _make_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    qq_share_mode: str,
    douyin_share_mode: str,
    card_ok: bool = True,
    oversize_video: bool = False,
    qq_message_include_url: bool = True,
    douyin_card_fallback_to_link: bool = True,
    cross_channel_context_hint: bool = True,
) -> tuple[
    ProactiveBrowseOrchestrator,
    _DualPlatformCompanionAPI,
    _FakeAstrBotContext,
    _FakeDmClientForShare,
    _FakeHttpForMedia,
    WatchStore,
]:
    api = _DualPlatformCompanionAPI()
    _install_fake_companion_modules(monkeypatch, api)
    ctx = _FakeAstrBotContext()
    http = _FakeHttpForMedia(oversize=oversize_video)
    dm_client = _FakeDmClientForShare(card_ok=card_ok, card_error="" if card_ok else "VIDEO_UNAVAILABLE")
    store = WatchStore(tmp_path / f"route_{qq_share_mode}_{douyin_share_mode}.sqlite3")
    await store.initialize()

    watch_cfg = WatchConfig(temp_dir=str(tmp_path / "tmp_work"))
    reactive = DouyinWatchService(
        context=ctx,
        http_transport=http,  # type: ignore[arg-type]
        browser_transport=None,
        understand_engine=types.SimpleNamespace(),  # type: ignore[arg-type]
        store=store,
        watch_config=watch_cfg,
        reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
        thumb_cache_dir=tmp_path / "thumbs",
    )
    bridge = CompanionBridge(context=ctx, config={"companion": {"prefer_private_companion": True}})
    pro_cfg = ProactiveConfig(
        qq_share_mode=qq_share_mode,  # type: ignore[arg-type]
        qq_video_max_mb=40,
        qq_message_include_url=qq_message_include_url,
        douyin_share_mode=douyin_share_mode,  # type: ignore[arg-type]
        douyin_card_fallback_to_link=douyin_card_fallback_to_link,
        douyin_target_friend_name="小明",
        cross_channel_context_hint=cross_channel_context_hint,
    )
    orch = ProactiveBrowseOrchestrator(
        http_transport=http,  # type: ignore[arg-type]
        browser_transport=None,
        watch_service=reactive,
        bridge=bridge,
        store=store,
        watch_config=watch_cfg,
        proactive_config=pro_cfg,
        dm_client=dm_client,  # type: ignore[arg-type]
    )
    return orch, api, ctx, dm_client, http, store


@pytest.mark.asyncio
async def test_matrix_qq_message_only_plus_douyin_card_only_with_cross_channel_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orch, api, ctx, dm_client, _http, store = await _make_orchestrator(
        monkeypatch,
        tmp_path,
        qq_share_mode="message_only",
        douyin_share_mode="card_only",
        card_ok=True,
    )
    try:
        out = await orch.deliver_cross_channel_share(_sample_digest(), reason="超可爱")
        assert out.accepted is True
        assert out.channel == "douyin+qq"
        assert out.delivered_count == 2

        # Douyin got native card only (no companion contact on douyin!)
        assert dm_client.card_calls == [("7660875690212492466", "小明")]
        assert dm_client.text_calls == []

        # QQ got companion contact ONLY on QQ target (`default` / `1000123456`) with cross-channel hint!
        assert len(api.proactive.contact_calls) == 1
        call = api.proactive.contact_calls[0]
        assert call["context"].scope.platform == "default"
        summary = call["intents"][0].thought.summary
        assert "我刚在抖音私信里把这条视频卡片分享给了对方" in summary
        assert ctx.sent_messages == []
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_matrix_qq_video_and_message_plus_douyin_off_cleans_temp_mp4(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orch, api, ctx, dm_client, http, store = await _make_orchestrator(
        monkeypatch,
        tmp_path,
        qq_share_mode="video_and_message",
        douyin_share_mode="off",
    )
    try:
        out = await orch.deliver_cross_channel_share(_sample_digest())
        assert out.accepted is True
        assert out.channel == "qq"
        assert dm_client.card_calls == []

        # QQ received direct video media AND companion commentary
        assert len(ctx.sent_messages) == 1
        umo, _chain = ctx.sent_messages[0]
        assert umo == "default:FriendMessage:1000123456"
        assert len(api.proactive.contact_calls) == 1
        assert api.proactive.contact_calls[0]["context"].scope.platform == "default"
        assert "我刚把这条抖音视频直接发到了QQ聊天里" in api.proactive.contact_calls[0]["intents"][0].thought.summary

        # Downloaded temp MP4 MUST be cleaned up in finally!
        assert len(http.downloaded_paths) == 1
        assert not http.downloaded_paths[0].exists()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_matrix_qq_off_plus_douyin_card_and_message_targets_douyin_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orch, api, ctx, dm_client, _http, store = await _make_orchestrator(
        monkeypatch,
        tmp_path,
        qq_share_mode="off",
        douyin_share_mode="card_and_message",
        card_ok=True,
    )
    try:
        out = await orch.deliver_cross_channel_share(_sample_digest())
        assert out.accepted is True
        assert out.channel == "douyin"
        assert dm_client.card_calls == [("7660875690212492466", "小明")]
        assert ctx.sent_messages == []

        # Companion message routed STRICTLY to douyin_main (`888001`), NOT QQ!
        assert len(api.proactive.contact_calls) == 1
        call = api.proactive.contact_calls[0]
        assert call["context"].scope.platform == "douyin_main"
        summary = call["intents"][0].thought.summary
        assert "我刚在抖音把这条视频卡片分享给了对方" in summary
        assert "无需重复粘贴原链接" in summary
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_matrix_qq_video_only_plus_douyin_message_only_and_oversize_degradation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orch, api, ctx, dm_client, http, store = await _make_orchestrator(
        monkeypatch,
        tmp_path,
        qq_share_mode="video_only",
        douyin_share_mode="message_only",
        oversize_video=True,
    )
    try:
        out = await orch.deliver_cross_channel_share(_sample_digest())
        assert out.accepted is True
        assert out.channel == "douyin+qq"
        assert dm_client.card_calls == []

        # QQ got degraded cover + link (NO QQ companion message)
        assert len(ctx.sent_messages) == 1
        assert ctx.sent_messages[0][0] == "default:FriendMessage:1000123456"
        assert any(o.reason == "cover_and_link" for o in out.outcomes)
        # Cover temp file cleaned up
        assert all(not p.exists() for p in http.downloaded_paths)

        # Douyin got companion message WITH URL
        assert len(api.proactive.contact_calls) == 1
        assert api.proactive.contact_calls[0]["context"].scope.platform == "douyin_main"
        assert "https://www.douyin.com/video/7660875690212492466" in api.proactive.contact_calls[0]["intents"][0].thought.summary
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_douyin_card_failure_falls_back_to_link_in_card_only_and_card_and_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. card_only failure -> falls back to direct link in /chat
    orch1, _api1, _ctx1, dm1, _http1, store1 = await _make_orchestrator(
        monkeypatch,
        tmp_path / "c1",
        qq_share_mode="off",
        douyin_share_mode="card_only",
        card_ok=False,
        douyin_card_fallback_to_link=True,
    )
    try:
        out1 = await orch1.deliver_cross_channel_share(_sample_digest())
        assert out1.accepted is True
        assert len(dm1.text_calls) == 1
        assert "https://www.douyin.com/video/7660875690212492466" in dm1.text_calls[0][1]
    finally:
        await store1.close()

    # 2. card_and_message failure -> companion message flips include_url=True
    orch2, api2, _ctx2, _dm2, _http2, store2 = await _make_orchestrator(
        monkeypatch,
        tmp_path / "c2",
        qq_share_mode="off",
        douyin_share_mode="card_and_message",
        card_ok=False,
        douyin_card_fallback_to_link=True,
    )
    try:
        out2 = await orch2.deliver_cross_channel_share(_sample_digest())
        assert out2.accepted is True
        assert len(api2.proactive.contact_calls) == 1
        summary = api2.proactive.contact_calls[0]["intents"][0].thought.summary
        assert "https://www.douyin.com/video/7660875690212492466" in summary
    finally:
        await store2.close()


def test_zero_unreferenced_conf_schema_keys_across_plugin_source() -> None:
    """Guarantee every single leaf key in _conf_schema.json is wired in non-test plugin code."""
    schema = json.loads((PLUGIN_ROOT / "_conf_schema.json").read_text(encoding="utf-8"))
    leaf_keys: list[tuple[str, str]] = []
    for section_name, section_obj in schema.items():
        items = section_obj.get("items") or {}
        for leaf_name in items:
            leaf_keys.append((section_name, leaf_name))

    # Concatenate all non-test Python source files in the plugin
    source_blobs: list[str] = []
    for py_path in PLUGIN_ROOT.rglob("*.py"):
        if "tests" in py_path.parts or "__pycache__" in py_path.parts:
            continue
        source_blobs.append(py_path.read_text(encoding="utf-8"))
    combined_source = "\n".join(source_blobs)

    unreferenced = [
        f"{sec}.{key}"
        for sec, key in leaf_keys
        if f'"{key}"' not in combined_source and f"'{key}'" not in combined_source
    ]
    assert unreferenced == [], f"Unreferenced _conf_schema.json keys found: {unreferenced}"
