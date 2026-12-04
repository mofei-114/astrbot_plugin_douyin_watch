"""Unit & integration tests for DouyinPlatformAdapter (AstrBot 4.29.4 + private_companion v7.5.2)."""

from __future__ import annotations

import asyncio
import base64
import types
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest

from douyin_watch.dm.adapter import (
    DouyinClientHandle,
    DouyinMessageEvent,
    DouyinPlatformAdapter,
    Image,
    MessageChain,
    Plain,
    bind_shared_runtime,
    build_astrbot_message_from_dm,
    extract_peer_uid_from_conv_id,
    get_active_douyin_adapter,
    merge_burst_dm_messages,
    unbind_shared_runtime,
)
from douyin_watch.models import DmMessage, DmQuotedRef, WatchConfig
from douyin_watch.transport.base import CaptchaError, DouyinTransportError


class _FakeSharedBrowser:
    def __init__(self, *, logged_in: bool = True, closed: bool = False) -> None:
        self.is_logged_in = logged_in
        self._closed = closed
        self.is_shutting_down = False
        self.captcha_tripped = False
        self.captcha_reason = ""
        self.dm_pinned = False

    def is_closed(self) -> bool:
        return self._closed

    def mark_captcha(self, reason: str) -> None:
        self.captcha_tripped = True
        self.captcha_reason = reason

    def clear_captcha(self) -> None:
        self.captcha_tripped = False
        self.captcha_reason = ""

    def set_dm_pinned(self, pinned: bool) -> None:
        self.dm_pinned = pinned

    async def check_login_session(self) -> bool:
        return self.is_logged_in


class _FakeDmClient:
    def __init__(self, *, polls: list[list[DmMessage]] | None = None) -> None:
        self.is_ready = True
        self.self_uid = "9000111"
        self.self_nickname = "陪伴小号"
        self._polls = list(polls or [])
        self.sent_texts: list[tuple[str, str]] = []
        self.sent_images: list[tuple[str, bytes | Path]] = []
        self.raise_captcha_on_poll = False

    async def ensure_chat_ready(self) -> tuple[str, str]:
        self.is_ready = True
        return self.self_uid, self.self_nickname

    async def poll_conversation(
        self,
        friend_name: str,
        *,
        since_server_id: int = 0,
        limit: int = 50,
        decrypt_images: bool = True,
    ) -> list[DmMessage]:
        if self.raise_captcha_on_poll:
            raise CaptchaError("verifycenter triggered")
        if not self._polls:
            return []
        batch = self._polls.pop(0)
        return [m for m in batch if m.server_id > since_server_id]

    async def send_text(self, friend_name: str, text: str, *, verify_delivery: bool = True) -> bool:
        self.sent_texts.append((friend_name, text))
        return True

    async def send_image(self, friend_name: str, payload: bytes | Path) -> bool:
        self.sent_images.append((friend_name, payload))
        return True


def _make_adapter(
    *,
    browser: _FakeSharedBrowser | None = None,
    dm_client: _FakeDmClient | None = None,
    watched: list[str] | None = None,
    tmp_path: Path | None = None,
) -> tuple[DouyinPlatformAdapter, asyncio.Queue[Any]]:
    unbind_shared_runtime()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    cfg = {
        "id": "douyin_main",
        "type": "douyin",
        "enable": True,
        "watched_conversations": watched if watched is not None else ["小明"],
        "active_poll_seconds": 3,
        "idle_poll_seconds": 15,
    }
    adapter = DouyinPlatformAdapter(cfg, {"friend_message_needs_wake_prefix": False}, queue)
    if browser is not None and dm_client is not None:
        wcfg = WatchConfig(
            dm_watched_conversations=tuple(watched if watched is not None else ["小明"]),
            dm_inter_bubble_delay_min_s=0.0,
            dm_inter_bubble_delay_max_s=0.0,
        )
        bind_shared_runtime(
            browser,  # type: ignore[arg-type]
            dm_client,  # type: ignore[arg-type]
            watch_config=wcfg,
            temp_dir=tmp_path,
        )
    return adapter, queue


@pytest.mark.asyncio
async def test_adapter_init_meta_and_client_liveness_contract(tmp_path: Path) -> None:
    browser = _FakeSharedBrowser(logged_in=False)
    dm_client = _FakeDmClient()
    adapter, _queue = _make_adapter(browser=browser, dm_client=dm_client, tmp_path=tmp_path)

    # 3-arg init & exact AstrBot metadata + private_companion connections.py appid/app_id contract (#51)
    meta = adapter.meta()
    assert meta.name == "douyin"
    assert meta.id == "douyin_main"
    assert adapter.appid == "douyin_main"
    assert adapter.app_id == "douyin_main"
    assert meta.support_streaming_message is False
    assert meta.support_proactive_message is True
    assert get_active_douyin_adapter() is adapter

    # Unlogged -> get_client() MUST return None (pauses private_companion proactive sends)
    assert adapter.get_client() is None

    # Logged in & healthy -> persistent identical handle
    browser.is_logged_in = True
    handle1 = adapter.get_client()
    handle2 = adapter.get_client()
    assert isinstance(handle1, DouyinClientHandle)
    assert handle1 is handle2
    assert handle1.is_shutting_down is False
    assert handle1.is_closed() is False

    # Captcha tripped -> get_client() immediately returns None and handle reports closed
    browser.mark_captcha("slider captcha")
    assert adapter.get_client() is None
    assert handle1.is_closed() is True

    browser.clear_captcha()
    assert adapter.get_client() is handle1

    # Terminate -> shuts down cleanly
    await adapter.terminate()
    assert adapter.get_client() is None
    assert handle1.is_shutting_down is True
    assert handle1.is_closed() is True
    unbind_shared_runtime()


@pytest.mark.asyncio
async def test_inbound_shared_video_and_note_cards_inject_canonical_urls(tmp_path: Path) -> None:
    history_msg = DmMessage(
        server_id=100,
        conv_id="0:1:9000111:888001",
        sender_uid="888001",
        sender_nickname="小明",
        created_at_ms=1700000000000,
        text="昨天的老消息",
    )
    video_card_msg = DmMessage(
        server_id=101,
        conv_id="0:1:9000111:888001",
        sender_uid="888001",
        sender_nickname="小明",
        created_at_ms=1700000010000,
        type_code=8,
        awe_type=800,
        shared_aweme_id="7660875690212492466",
        shared_media_hint="video",
        shared_title="橘猫偷吃冻干现场",
        shared_author="阿橘日常",
    )
    note_card_msg = DmMessage(
        server_id=102,
        conv_id="0:1:9000111:888001",
        sender_uid="888001",
        sender_nickname="小明",
        created_at_ms=1700000020000,
        type_code=77,
        awe_type=0,
        shared_aweme_id="7312345678901234567",
        shared_media_hint="note",
        shared_title="秋天银杏拍照攻略",
        shared_author="摄影师小李",
        quoted=DmQuotedRef(server_id=100, text="推荐点好看的", nickname="陪伴小号"),
        image_bytes_list=[b"\xff\xd8\xff\xe0FAKEJPEG"],
    )

    browser = _FakeSharedBrowser(logged_in=True)
    dm_client = _FakeDmClient(polls=[[history_msg], [video_card_msg, note_card_msg]])
    adapter, queue = _make_adapter(browser=browser, dm_client=dm_client, tmp_path=tmp_path)

    # Poll 1: bootstrap high-water mark without replaying old history
    count1 = await adapter.poll_once()
    assert count1 == 0
    assert queue.empty()
    assert adapter.resolve_friend_for_session("888001") == "小明"

    # Poll 2: commits both new card messages
    count2 = await adapter.poll_once()
    assert count2 == 2

    ev1 = queue.get_nowait()
    assert isinstance(ev1, DouyinMessageEvent)
    assert ev1.adapter is adapter
    assert ev1.bot is adapter.get_client()
    assert ev1.session_id == "888001"
    assert "https://www.douyin.com/video/7660875690212492466" in ev1.message_str
    assert "橘猫偷吃冻干现场" in ev1.message_str

    ev2 = queue.get_nowait()
    assert isinstance(ev2, DouyinMessageEvent)
    assert "https://www.douyin.com/note/7312345678901234567" in ev2.message_str
    assert "[引用 陪伴小号: 推荐点好看的]" in ev2.message_str
    # Image component attached from decrypted inbound bytes
    assert any(type(c).__name__ == "Image" for c in ev2.message_obj.message)

    await adapter.terminate()
    unbind_shared_runtime()


@pytest.mark.asyncio
async def test_outbound_send_by_session_drops_record_poke_and_handles_streaming(
    tmp_path: Path,
) -> None:
    browser = _FakeSharedBrowser(logged_in=True)
    dm_client = _FakeDmClient()
    adapter, _queue = _make_adapter(browser=browser, dm_client=dm_client, tmp_path=tmp_path)
    adapter.register_peer_mapping("888001", "小明")

    # Fake QQ-only components (Record & Poke) alongside real Plain & Image
    class FakeRecord:
        type = "Record"
        file = "/tmp/tts.wav"

    class FakePoke:
        type = "Poke"
        id = 126

    b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\nFAKEPNG").decode("ascii")
    img_comp = types.SimpleNamespace(type="Image", file=f"base64://{b64_png}", path="", url="")

    session = types.SimpleNamespace(session_id="888001", platform_id="douyin_main")
    long_text = "A" * 2100 + "结尾"
    chain = MessageChain([Plain(long_text), FakeRecord(), FakePoke(), img_comp])

    await adapter.send_by_session(session, chain)

    # Text chunked <= 2000 chars; Record and Poke gracefully dropped (no "[Record]"/"[Poke]")
    assert len(dm_client.sent_texts) == 2
    assert all(friend == "小明" for friend, _ in dm_client.sent_texts)
    assert all(len(txt) <= 2000 for _, txt in dm_client.sent_texts)
    joined_sent = "".join(txt for _, txt in dm_client.sent_texts)
    assert "Record" not in joined_sent
    assert "Poke" not in joined_sent
    assert joined_sent.endswith("结尾")

    # Image delivered as bytes
    assert len(dm_client.sent_images) == 1
    assert dm_client.sent_images[0][0] == "小明"
    assert dm_client.sent_images[0][1] == b"\x89PNG\r\n\x1a\nFAKEPNG"

    # send_streaming collects chunks and sends cleanly
    dm_client.sent_texts.clear()
    abm = build_astrbot_message_from_dm(
        DmMessage(server_id=200, conv_id="c1", sender_uid="888001", text="hi"),
        friend_name="小明",
        self_id="9000111",
    )
    event = DouyinMessageEvent(
        message_str="hi",
        message_obj=abm,
        platform_meta=adapter.meta(),
        session_id="888001",
        adapter=adapter,
        client=adapter.get_client(),
        friend_name="小明",
    )

    async def _gen() -> AsyncGenerator[MessageChain, None]:
        yield MessageChain([Plain("第一段")])
        yield MessageChain([Plain("第二段")])

    await event.send_streaming(_gen())
    assert dm_client.sent_texts == [("小明", "第一段第二段")]

    await adapter.terminate()
    unbind_shared_runtime()


def test_burst_merge_keeps_cards_separate_and_merges_plain() -> None:
    msgs = [
        DmMessage(server_id=1, conv_id="c1", sender_uid="u1", created_at_ms=10, text="在吗"),
        DmMessage(server_id=2, conv_id="c1", sender_uid="u1", created_at_ms=20, text="快看这个"),
        DmMessage(
            server_id=3,
            conv_id="c1",
            sender_uid="u1",
            created_at_ms=30,
            shared_aweme_id="7660875690212492466",
            shared_media_hint="video",
        ),
    ]
    merged = merge_burst_dm_messages(msgs)
    assert len(merged) == 2
    assert merged[0].text == "在吗\n快看这个"
    assert merged[0].server_id == 2
    assert merged[1].shared_aweme_id == "7660875690212492466"


def test_inbound_tuple_image_bytes_and_no_duplicate_card_url(tmp_path: Path) -> None:
    """Regression for #55 #3 & #6: `(bytes, ext)` tuples unpack cleanly and card URL is not duplicated."""
    msg = DmMessage(
        server_id=301,
        conv_id="0:1:9000111:888001",
        sender_uid="888001",
        sender_nickname="小明",
        type_code=8,
        awe_type=800,
        shared_aweme_id="7660875690212492466",
        shared_media_hint="video",
        shared_title="橘猫偷吃冻干",
        shared_author="阿橘日常",
        # Mirror imapi_proto.py:509 setting msg.text with canonical URL already included
        text="[转发抖音视频: 橘猫偷吃冻干] https://www.douyin.com/video/7660875690212492466",
        # Mirror models.py:500 & client.py:463 tuple[bytes, str] shape
        image_bytes_list=[(b"\xff\xd8\xff\xe0REALJPEG", ".jpg")],  # type: ignore[list-item]
    )

    abm_disk = build_astrbot_message_from_dm(
        msg,
        friend_name="小明",
        self_id="9000111",
        inbound_image_dir=tmp_path / "dm_imgs",
    )
    # URL appears ONCE (no duplicate card line!)
    assert abm_disk.message_str.count("https://www.douyin.com/video/7660875690212492466") == 1
    saved_file = tmp_path / "dm_imgs" / "dm_301_01.jpg"
    assert saved_file.is_file()
    assert saved_file.read_bytes() == b"\xff\xd8\xff\xe0REALJPEG"
    assert any(type(c).__name__ == "Image" for c in abm_disk.message)

    # Also works cleanly without inbound_image_dir (in-memory Image.fromBytes)
    abm_mem = build_astrbot_message_from_dm(
        msg,
        friend_name="小明",
        self_id="9000111",
        inbound_image_dir=None,
    )
    assert any(type(c).__name__ == "Image" for c in abm_mem.message)


@pytest.mark.asyncio
async def test_cold_start_probe_peer_map_persistence_and_conv_cache_extraction(
    tmp_path: Path,
) -> None:
    """Regression for #55 #4a & #4b: cold-start launch_if_needed + persistent peer map + conv_cache UID."""
    assert extract_peer_uid_from_conv_id("0:1:9000111:888001", "9000111") == "888001"
    assert extract_peer_uid_from_conv_id("0:1:888002:9000111", "9000111") == "888002"
    assert extract_peer_uid_from_conv_id("0:1:9000111:888001", "") == ""

    probe_flags: list[bool] = []

    class ColdBrowser(_FakeSharedBrowser):
        async def check_login_session(self, *, launch_if_needed: bool = False) -> bool:
            probe_flags.append(launch_if_needed)
            return self.is_logged_in

    browser = ColdBrowser(logged_in=False)
    dm_client = _FakeDmClient(polls=[[], []])
    dm_client.conv_cache = {  # type: ignore[attr-defined]
        "小明": ("0:1:9000111:888001", 1001),
        "小红": ("0:1:888002:9000111", 1002),
    }
    peer_map_file = tmp_path / "dm_peer_map.json"

    unbind_shared_runtime()
    adapter = DouyinPlatformAdapter(
        {
            "id": "douyin_main",
            "type": "douyin",
            "watched_conversations": ["小明", "小红"],
        },
        {},
        asyncio.Queue(),
    )
    bind_shared_runtime(
        browser,  # type: ignore[arg-type]
        dm_client,  # type: ignore[arg-type]
        watch_config=WatchConfig(
            dm_watched_conversations=("小明", "小红"),
            dm_inter_bubble_delay_min_s=0.0,
            dm_inter_bubble_delay_max_s=0.0,
        ),
        temp_dir=tmp_path,
        peer_map_path=peer_map_file,
    )

    # First poll probes cold start with launch_if_needed=True; second poll does NOT relaunch Edge
    assert await adapter.poll_once() == 0
    assert await adapter.poll_once() == 0
    assert probe_flags == [True, False]

    # Once logged in, bootstrap learns BOTH peers from conv_cache even with empty message history!
    browser.is_logged_in = True
    assert await adapter.poll_once() == 0
    assert adapter.resolve_friend_for_session("888001") == "小明"
    assert adapter.resolve_friend_for_session("888002") == "小红"
    assert peer_map_file.is_file()
    await adapter.terminate()

    # Simulate restart: brand-new adapter loads persisted dm_peer_map.json immediately before any poll!
    adapter2 = DouyinPlatformAdapter(
        {
            "id": "douyin_main",
            "type": "douyin",
            "watched_conversations": ["小明", "小红"],
        },
        {},
        asyncio.Queue(),
    )
    assert adapter2.resolve_friend_for_session("888001") == "小明"
    assert adapter2.resolve_friend_for_session("888002") == "小红"
    await adapter2.terminate()
    unbind_shared_runtime()


@pytest.mark.asyncio
async def test_send_by_session_raises_on_unhealthy_unmapped_or_false_return(
    tmp_path: Path,
) -> None:
    """Regression for #55 #4c: fail-loud DouyinTransportError so ledger never logs false delivered."""
    browser = _FakeSharedBrowser(logged_in=False)

    class FailingDmClient(_FakeDmClient):
        def __init__(self) -> None:
            super().__init__()
            self.fail_text = False
            self.fail_image = False

        async def send_text(self, friend_name: str, text: str, *, verify_delivery: bool = True) -> bool:
            if self.fail_text:
                return False
            return await super().send_text(friend_name, text, verify_delivery=verify_delivery)

        async def send_image(self, friend_name: str, payload: bytes | Path) -> bool:
            if self.fail_image:
                return False
            return await super().send_image(friend_name, payload)

    dm_client = FailingDmClient()
    adapter, _q = _make_adapter(
        browser=browser,
        dm_client=dm_client,
        watched=["小明", "小红"],
        tmp_path=tmp_path,
    )
    sess = types.SimpleNamespace(session_id="888001", platform_id="douyin_main")

    # 1. Unhealthy / unlogged -> MUST raise DouyinTransportError
    with pytest.raises(DouyinTransportError, match="not logged in or healthy"):
        await adapter.send_by_session(sess, MessageChain([Plain("hello")]))

    # 2. Unmapped numeric session_id with >=2 watched friends -> MUST raise DouyinTransportError
    browser.is_logged_in = True
    with pytest.raises(DouyinTransportError, match="Cannot resolve Douyin target friend"):
        await adapter.send_by_session(sess, MessageChain([Plain("hello")]))

    # 3. dm_client.send_text returning False -> MUST raise DouyinTransportError
    adapter.register_peer_mapping("888001", "小明")
    dm_client.fail_text = True
    with pytest.raises(DouyinTransportError, match="text delivery failed"):
        await adapter.send_by_session(sess, MessageChain([Plain("hello")]))

    # 4. dm_client.send_image returning False -> MUST raise DouyinTransportError
    dm_client.fail_text = False
    dm_client.fail_image = True
    b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\nFAKEPNG").decode("ascii")
    img_comp = types.SimpleNamespace(type="Image", file=f"base64://{b64_png}", path="", url="")
    with pytest.raises(DouyinTransportError, match="image delivery failed"):
        await adapter.send_by_session(sess, MessageChain([img_comp]))

    await adapter.terminate()
    unbind_shared_runtime()
