"""Unit tests for SharedBrowserManager, DouyinDmClient, BrowserXhr sharing, and STT routing."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from douyin_watch.dm.client import (
    DouyinDmClient,
    chunk_dm_text,
    clean_conversation_title,
    convert_image_for_douyin_dm,
    match_conversation_title,
    parse_share_panel_friend_name,
)
from douyin_watch.dm.imapi_proto import (
    build_get_by_conversation_request,
    encode_field_bytes,
    encode_field_string,
    encode_field_varint,
)
from douyin_watch.media.understand import VideoUnderstandingEngine
from douyin_watch.models import WatchConfig
from douyin_watch.transport.base import CaptchaError, DouyinNotFoundError
from douyin_watch.transport.browser_xhr import (
    XHR_FEED_PATH,
    BrowserXhrTransport,
)
from douyin_watch.transport.shared_browser import (
    SharedBrowserManager,
    parse_cookies,
)


def test_parse_cookies_json_and_header_string() -> None:
    json_raw = json.dumps(
        [
            {"name": "sessionid", "value": "abc123", "httpOnly": True, "sameSite": "no_restriction"},
            {"name": "ttwid", "value": "t1", "domain": ".douyin.com", "expirationDate": 1999999999},
        ]
    )
    c1 = parse_cookies(json_raw)
    assert len(c1) == 2
    assert c1[0]["name"] == "sessionid" and c1[0]["domain"] == ".douyin.com"
    assert c1[0]["sameSite"] == "None"
    assert c1[1]["expires"] == 1999999999.0

    header_raw = "Cookie: sessionid=xyz999; ttwid=t2; badpair"
    c2 = parse_cookies(header_raw)
    assert len(c2) == 2
    assert c2[0]["name"] == "sessionid" and c2[0]["value"] == "xyz999"
    assert c2[1]["name"] == "ttwid" and c2[1]["path"] == "/"


def test_dm_watch_config_mapping_and_helpers() -> None:
    cfg = WatchConfig.from_mapping(
        {
            "understanding": {"stt_provider_id": "stt/whisper-1"},
            "proactive": {
                "douyin_target_friend_name": "好友小明",
                "douyin_card_fallback_to_link": False,
            },
            "dm": {
                "watched_conversations": ["好友小明", "测试号"],
                "active_poll_seconds": 3,
                "idle_poll_seconds": 20,
                "daily_recycle_hour": 5,
                "inter_bubble_delay_min_s": 1.5,
                "inter_bubble_delay_max_s": 2.5,
                "login_timeout_s": 120,
            },
        }
    )
    assert cfg.stt_provider_id == "stt/whisper-1"
    assert cfg.dm_watched_conversations == ("好友小明", "测试号")
    assert cfg.dm_active_poll_seconds == 3.0
    assert cfg.dm_idle_poll_seconds == 20.0
    assert cfg.dm_daily_recycle_hour == 5
    assert cfg.dm_inter_bubble_delay_min_s == 1.5
    assert cfg.dm_inter_bubble_delay_max_s == 2.5
    assert cfg.dm_login_timeout_s == 120
    assert cfg.dm_share_friend_name == "好友小明"
    assert cfg.dm_card_fallback_to_link is False

    assert clean_conversation_title("好友小明\n3\n03:27") == "好友小明"
    assert match_conversation_title(["陌生人", "好友小明\n1\n昨天"], "好友小明") == 1
    assert match_conversation_title(["陌生人"], "不存在的人") is None
    assert parse_share_panel_friend_name("好友小明 3 分享") == "好友小明"
    assert len(chunk_dm_text("你好世界。" * 600, max_chars=2000)) >= 2


def test_convert_image_for_douyin_dm_converts_webp_to_png() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color=(120, 180, 240)).save(buf, format="WEBP")
    webp_bytes = buf.getvalue()
    assert webp_bytes[:4] == b"RIFF"

    out_bytes, filename, mime = convert_image_for_douyin_dm(webp_bytes)
    assert filename == "image.png"
    assert mime == "image/png"
    assert out_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    # JPEG passes through intact.
    jbuf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(200, 50, 50)).save(jbuf, format="JPEG")
    j_out, j_name, j_mime = convert_image_for_douyin_dm(jbuf.getvalue())
    assert j_name == "image.jpg" and j_mime == "image/jpeg" and j_out[:3] == b"\xff\xd8\xff"


@pytest.mark.asyncio
async def test_understand_prefers_configured_stt_provider_id(tmp_path: Path) -> None:
    audio_file = tmp_path / "a.mp3"
    audio_file.write_bytes(b"ID3" + b"0" * 50)

    class _NamedStt:
        def __init__(self, label: str) -> None:
            self.label = label

        async def get_text(self, audio_url: str) -> str:
            return f"from:{self.label}"

    class _Ctx:
        def get_provider_by_id(self, pid: str) -> Any:
            return _NamedStt(pid) if pid == "stt/custom" else None

        async def get_using_stt_provider_async(self) -> Any:
            return _NamedStt("default_async")

    engine = VideoUnderstandingEngine(
        _Ctx(), WatchConfig(stt_provider_id="stt/custom", use_stt_fallback=True)
    )
    assert await engine._try_stt_transcribe(audio_file) == "from:stt/custom"

    engine_fallback = VideoUnderstandingEngine(
        _Ctx(), WatchConfig(stt_provider_id="", use_stt_fallback=True)
    )
    assert await engine_fallback._try_stt_transcribe(audio_file) == "from:default_async"


# ------------------------------------------------------------------
# Mock Patchright Harness for SharedBrowserManager + BrowserXhr + DM
# ------------------------------------------------------------------


class _FakeLocator:
    def __init__(self, page: _MockPage, selector: str) -> None:
        self._page = page
        self._sel = selector

    @property
    def first(self) -> _FakeLocator:
        return self

    async def count(self) -> int:
        return 1 if self._sel in self._page.visible_selectors else 0

    async def is_visible(self) -> bool:
        return self._sel in self._page.visible_selectors

    async def click(self, **kwargs: Any) -> None:
        self._page.clicks.append(self._sel)

    async def screenshot(self, *, path: str) -> None:
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\nFAKEQR")


class _FakeKeyboard:
    def __init__(self, page: _MockPage) -> None:
        self._page = page

    async def press(self, key: str) -> None:
        self._page.keys.append(key)

    async def insert_text(self, text: str) -> None:
        self._page.inserted_texts.append(text)


class _FakeMouse:
    def __init__(self, page: _MockPage) -> None:
        self._page = page

    async def move(self, x: float, y: float) -> None:
        self._page.mouse_moves.append((x, y))
        if self._page.on_mouse_move:
            self._page.on_mouse_move(self._page, x, y)

    async def wheel(self, dx: float, dy: float) -> None:
        return None


class _MockPage:
    def __init__(self) -> None:
        self.url: str = "about:blank"
        self.closed: bool = False
        self.visible_selectors: set[str] = set()
        self.clicks: list[str] = []
        self.keys: list[str] = []
        self.inserted_texts: list[str] = []
        self.mouse_moves: list[tuple[float, float]] = []
        self._handlers: dict[str, list[Any]] = {}
        self.keyboard = _FakeKeyboard(self)
        self.mouse = _FakeMouse(self)
        self.evaluate_handler: Any = None
        self.goto_handler: Any = None
        self.on_mouse_move: Any = None

    def is_closed(self) -> bool:
        return self.closed

    def on(self, event: str, fn: Any) -> None:
        self._handlers.setdefault(event, []).append(fn)

    def remove_listener(self, event: str, fn: Any) -> None:
        if event in self._handlers and fn in self._handlers[event]:
            self._handlers[event].remove(fn)

    def emit(self, event: str, payload: Any) -> None:
        for fn in list(self._handlers.get(event, ())):
            fn(payload)

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(self, selector)

    async def set_viewport_size(self, size: dict[str, int]) -> None:
        return None

    async def goto(self, url: str, **kwargs: Any) -> None:
        self.url = url
        if self.goto_handler:
            self.goto_handler(self, url)

    async def title(self) -> str:
        return "抖音"

    async def screenshot(self, *, path: str) -> None:
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\nVIEWPORT")

    async def evaluate(self, script: str, arg: Any = None) -> Any:
        if self.evaluate_handler:
            return self.evaluate_handler(self, script, arg)
        return None

    async def close(self) -> None:
        self.closed = True


class _MockContext:
    def __init__(self, page_factory: Any) -> None:
        self._page_factory = page_factory
        self.pages: list[_MockPage] = []
        self.stored_cookies: list[dict[str, Any]] = []
        self.closed: bool = False

    async def new_page(self) -> _MockPage:
        p = self._page_factory()
        self.pages.append(p)
        return p

    async def cookies(self, *urls: str) -> list[dict[str, Any]]:
        return list(self.stored_cookies)

    async def add_cookies(self, cookies: list[dict[str, Any]]) -> None:
        self.stored_cookies.extend(cookies)

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_shared_browser_qr_login_cookies_recycle_and_xhr_temp_tab(
    tmp_path: Path,
) -> None:
    contexts: list[_MockContext] = []
    pages_created: list[_MockPage] = []
    next_page_hook: list[Any] = []
    rss_value = [100.0]

    def _make_page() -> _MockPage:
        p = _MockPage()
        if next_page_hook:
            next_page_hook.pop(0)(p)
        pages_created.append(p)
        return p

    class _FakeChromium:
        async def launch_persistent_context(self, **kwargs: Any) -> _MockContext:
            ctx = _MockContext(_make_page)
            contexts.append(ctx)
            return ctx

    class _FakePw:
        chromium = _FakeChromium()

    class _FakePwMgr:
        async def __aenter__(self) -> _FakePw:
            return _FakePw()

        async def __aexit__(self, *args: Any) -> None:
            return None

    mgr = SharedBrowserManager(
        WatchConfig(
            browser_user_data_dir=str(tmp_path / "edge_shared"),
            browser_idle_close_s=0.0,
            browser_xhr_wait_s=1.0,
            dm_max_rss_mb=500,
        ),
        playwright_factory=_FakePwMgr,
        rss_provider=lambda: rss_value[0],
    )

    try:
        # 1. QR capture + wait_for_login_session
        def _qr_setup(p: _MockPage) -> None:
            p.visible_selectors.add('img[src*="qrcode"]')

        next_page_hook.append(_qr_setup)
        qr_path = tmp_path / "login_qr.png"
        qr_res = await mgr.capture_login_qr(qr_path)
        assert qr_res.ok is True and qr_res.reason == "qr_captured" and qr_path.is_file()

        # Simulate user scanning QR -> non-empty sessionid appears
        contexts[0].stored_cookies = [{"name": "sessionid", "value": "live_sess_123"}]

        def _chat_setup(p: _MockPage) -> None:
            p.evaluate_handler = lambda _p, _s, _a: {"uid": "10001", "nickname": "小号机器人"}

        next_page_hook.append(_chat_setup)
        login_res = await mgr.wait_for_login_session(timeout_s=5, poll_interval_s=0.05)
        assert login_res.ok is True
        assert login_res.self_uid == "10001"
        assert login_res.self_nickname == "小号机器人"
        assert mgr.is_logged_in is True
        assert mgr.is_closed() is False

        # 2. BrowserXhrTransport reuses the SAME SharedBrowserManager context via temp_tab()
        @dataclass
        class _FakeResp:
            url: str
            data: dict[str, Any]
            status: int = 200

            async def json(self) -> dict[str, Any]:
                return self.data

        def _xhr_setup(p: _MockPage) -> None:
            def _on_goto(pg: _MockPage, url: str) -> None:
                pg.emit(
                    "response",
                    _FakeResp(
                        f"https://www.douyin.com{XHR_FEED_PATH}",
                        {
                            "aweme_list": [
                                {
                                    "aweme_id": "7660875690212492466",
                                    "desc": "共享浏览器测试视频",
                                    "duration": 10000,
                                    "author": {"nickname": "作者A"},
                                    "video": {"play_addr": {"url_list": ["https://cdn/a.mp4"]}},
                                }
                            ]
                        },
                    ),
                )

            p.goto_handler = _on_goto

        next_page_hook.append(_xhr_setup)
        xhr_transport = BrowserXhrTransport(mgr.config, shared_browser=mgr)
        items = await xhr_transport.browse_feed(limit=3)
        assert len(items) == 1 and items[0].aweme_id == "7660875690212492466"
        # Still ONLY 1 browser context launched, Tab 0 /chat stays open, Tab 1 temp tab was closed!
        assert len(contexts) == 1
        assert pages_created[-1].closed is True
        assert mgr._chat_page is not None and not mgr._chat_page.closed

        # Closing BrowserXhrTransport must NOT shut down the shared manager!
        await xhr_transport.close()
        assert mgr.is_closed() is False

        # 3. RSS cap triggers clean recycle on next access
        rss_value[0] = 600.0
        async with mgr.temp_tab() as recycled_tab:
            await recycled_tab.goto("about:blank")
        assert len(contexts) == 2

        # 4. Cookie import validates sessionid
        bad_cookie = await mgr.import_cookies("ttwid=only_ttwid")
        assert bad_cookie.ok is False
        ok_cookie = await mgr.import_cookies("sessionid=cookie_sess; ttwid=abc")
        assert ok_cookie.ok is True and ok_cookie.reason == "cookies_imported"
    finally:
        await mgr.close()
        assert mgr.is_shutting_down is True
        assert mgr.is_closed() is True


@pytest.mark.asyncio
async def test_dm_client_poll_send_and_hover_share_state_machine(tmp_path: Path) -> None:
    conv_id = "0:1:10001:20002"
    short_id = 777888999
    sample_aweme = "7660875690212492466"

    msg_body = (
        encode_field_string(1, conv_id)
        + encode_field_varint(3, 90001)
        + encode_field_varint(4, 1_733_300_000_000_000)
        + encode_field_varint(6, 8)
        + encode_field_varint(7, 20002)
        + encode_field_string(
            8,
            json.dumps(
                {
                    "aweType": 800,
                    "awemeType": 0,
                    "itemId": sample_aweme,
                    "content_title": "猫咪视频",
                    "content_name": "博主",
                },
                ensure_ascii=False,
            ),
        )
        + encode_field_varint(11, 0)
        + encode_field_string(14, "sec_friend")
    )
    self_echo_body = (
        encode_field_string(1, conv_id)
        + encode_field_varint(3, 90002)
        + encode_field_varint(4, 1_733_300_005_000_000)
        + encode_field_varint(6, 7)
        + encode_field_varint(7, 10001)
        + encode_field_string(8, json.dumps({"text": "哈哈太可爱了！"}, ensure_ascii=False))
        + encode_field_varint(11, 0)
    )
    imapi_resp_bytes = encode_field_bytes(
        6,
        encode_field_bytes(
            301,
            encode_field_bytes(1, msg_body) + encode_field_bytes(1, self_echo_body),
        ),
    )
    imapi_resp_b64 = base64.b64encode(imapi_resp_bytes).decode("ascii")
    captured_req_buf = build_get_by_conversation_request(conv_id, short_id)

    page_modes: list[str] = ["chat", "share_ok", "share_redirect", "share_not_found", "share_captcha"]
    opened_tabs: list[_MockPage] = []

    def _make_page() -> _MockPage:
        mode = page_modes.pop(0) if page_modes else "chat"
        p = _MockPage()
        opened_tabs.append(p)

        if mode == "chat":
            def _chat_eval(pg: _MockPage, script: str, arg: Any) -> Any:
                if "curLoginUserInfo" in script:
                    return {"uid": "10001", "nickname": "小号机器人"}
                if "usersInfoMap" in script:
                    return {"sec_friend": "好友小明"}
                if "itemSels" in script and "titleSels" in script:
                    return [{"idx": 0, "title": "好友小明\n1\n10:00"}]
                if "args.index" in script:
                    # Clicking conversation triggers initial get_by_conversation POST request.
                    @dataclass
                    class _FakeReq:
                        method: str = "POST"
                        url: str = "https://imapi.douyin.com/v1/message/get_by_conversation"
                        post_data_buffer: bytes = captured_req_buf

                    pg.emit("request", _FakeReq())
                    return True
                if "XMLHttpRequest" in script:
                    return imapi_resp_b64
                if "for (const sel of sels)" in script:
                    return '[data-e2e="msg-input"] [contenteditable="true"]'
                if "ClipboardEvent" in script:
                    return True
                return True

            p.evaluate_handler = _chat_eval

        elif mode == "share_ok":
            state = {"panel_open": False, "clicked": False}

            def _move(pg: _MockPage, x: float, y: float) -> None:
                if x > 500:
                    state["panel_open"] = True

            p.on_mouse_move = _move

            def _share_eval(pg: _MockPage, script: str, arg: Any) -> Any:
                if "getBoundingClientRect" in script and "cx" in script:
                    return {"cx": 900, "cy": 500}
                if "分享给朋友|复制链接" in script and "ALREADY_SENT" not in script and "捎句话" not in script:
                    return state["panel_open"]
                if "ALREADY_SENT" in script:
                    assert arg["selfNick"] == "小号机器人"
                    assert arg["target"] == "好友小明"
                    state["clicked"] = True
                    return {"status": "CLICKED", "matched": "好友小明"}
                if "捎句话" in script:
                    return state["clicked"]
                return False

            p.evaluate_handler = _share_eval

        elif mode == "share_redirect":
            def _redir(pg: _MockPage, url: str) -> None:
                pg.url = "https://www.douyin.com/jingxuan"

            p.goto_handler = _redir

        elif mode == "share_not_found":
            state = {"panel_open": False}

            def _move2(pg: _MockPage, x: float, y: float) -> None:
                if x > 500:
                    state["panel_open"] = True

            p.on_mouse_move = _move2

            def _nf_eval(pg: _MockPage, script: str, arg: Any) -> Any:
                if "getBoundingClientRect" in script and "cx" in script:
                    return {"cx": 900, "cy": 500}
                if "ALREADY_SENT" in script:
                    return {"status": "FRIEND_NOT_FOUND"}
                return state["panel_open"]

            p.evaluate_handler = _nf_eval

        elif mode == "share_captcha":
            def _cap(pg: _MockPage, url: str) -> None:
                pg.url = "https://rmc.bytedance.com/verifycenter/captcha"

            p.goto_handler = _cap

        return p

    ctx = _MockContext(_make_page)
    ctx.stored_cookies = [{"name": "sessionid", "value": "sess_ok"}]

    class _FakeChromium:
        async def launch_persistent_context(self, **kwargs: Any) -> _MockContext:
            return ctx

    class _FakePw:
        chromium = _FakeChromium()

    class _FakePwMgr:
        async def __aenter__(self) -> _FakePw:
            return _FakePw()

        async def __aexit__(self, *args: Any) -> None:
            return None

    mgr = SharedBrowserManager(
        WatchConfig(
            browser_user_data_dir=str(tmp_path / "dm_edge"),
            browser_idle_close_s=0.0,
            dm_inter_bubble_delay_min_s=0.0,
            dm_inter_bubble_delay_max_s=0.0,
        ),
        playwright_factory=_FakePwMgr,
    )
    dm = DouyinDmClient(mgr)

    try:
        # 1. Poll conversation: resolves (conv_id, short_id) + decodes video card + filters self
        msgs = await dm.poll_conversation("好友小明", since_server_id=0, decrypt_images=False)
        assert dm.conv_cache["好友小明"] == (conv_id, short_id)
        assert len(msgs) == 1
        assert msgs[0].shared_aweme_id == sample_aweme
        assert msgs[0].shared_media_hint == "video"

        # 2. Send text verifies delivery via imapi read-back
        ok_send = await dm.send_text(
            "好友小明", "哈哈太可爱了！", verify_delivery=True, inter_bubble_sleep=False
        )
        assert ok_send is True

        # Wrong conversation name refuses to send (safety guard!)
        with pytest.raises(DouyinNotFoundError):
            await dm.send_text("陌生人", "不要发错人", inter_bubble_sleep=False)

        # 3. Hover-share happy path (hovers via mouse.move, verifies 捎句话, closes temp tab)
        res_ok = await dm.share_video_card(
            sample_aweme,
            "好友小明",
            poll_interval_s=0.05,
            page_wait_s=2.0,
            hover_wait_s=0.05,
            confirm_wait_s=0.05,
        )
        assert res_ok.ok is True and res_ok.mode == "card"
        assert opened_tabs[-1].closed is True
        assert any(x > 500 for x, _ in opened_tabs[-1].mouse_moves)

        # 4. /jingxuan redirect returns VIDEO_UNAVAILABLE + fallback_recommended=True
        res_redir = await dm.share_video_card(
            sample_aweme,
            "好友小明",
            poll_interval_s=0.05,
            page_wait_s=2.0,
            hover_wait_s=0.05,
            confirm_wait_s=0.05,
        )
        assert res_redir.ok is False
        assert res_redir.error == "VIDEO_UNAVAILABLE"
        assert res_redir.fallback_recommended is True
        assert opened_tabs[-1].closed is True

        # 5. Friend not found returns FRIEND_NOT_FOUND + fallback_recommended=True
        res_nf = await dm.share_video_card(
            sample_aweme,
            "好友小明",
            poll_interval_s=0.05,
            page_wait_s=2.0,
            hover_wait_s=0.05,
            confirm_wait_s=0.05,
        )
        assert res_nf.ok is False
        assert res_nf.error == "FRIEND_NOT_FOUND"
        assert res_nf.fallback_recommended is True

        # 6. Captcha URL immediately trips breaker and raises CaptchaError
        with pytest.raises(CaptchaError):
            await dm.share_video_card(
                sample_aweme,
                "好友小明",
                poll_interval_s=0.05,
                page_wait_s=2.0,
            )
        assert mgr.captcha_tripped is True
        assert mgr.is_closed() is True
    finally:
        await dm.close()
        await mgr.close()


@pytest.mark.asyncio
async def test_cold_start_check_login_session_and_empty_self_uid_fail_closed(
    tmp_path: Path,
) -> None:
    """Regression tests for #55 items #1 (cold-start recovery) and #2 (self_uid echo guard)."""
    launch_count = 0
    saved_cookies: list[dict[str, Any]] = []

    def _make_empty_uid_page() -> _MockPage:
        p = _MockPage()
        conv_id = "0:1:10001:20002"
        self_only_body = (
            encode_field_string(1, conv_id)
            + encode_field_varint(3, 91001)
            + encode_field_varint(4, 1_733_300_000_000_000)
            + encode_field_varint(6, 7)
            + encode_field_varint(7, 10001)
            + encode_field_string(8, json.dumps({"text": "机器人自己的回复"}, ensure_ascii=False))
        )
        resp_b64 = base64.b64encode(
            encode_field_bytes(6, encode_field_bytes(301, encode_field_bytes(1, self_only_body)))
        ).decode("ascii")

        def _eval(pg: _MockPage, script: str, arg: Any) -> Any:
            if "curLoginUserInfo" in script:
                return {"uid": "", "nickname": ""}
            if "XMLHttpRequest" in script:
                return resp_b64
            if "usersInfoMap" in script:
                return {}
            return None

        p.evaluate_handler = _eval
        return p

    class _FakeChromium:
        async def launch_persistent_context(self, **kwargs: Any) -> _MockContext:
            nonlocal launch_count
            launch_count += 1
            c = _MockContext(_make_empty_uid_page)
            c.stored_cookies = list(saved_cookies)
            return c

    class _FakePw:
        chromium = _FakeChromium()

    class _FakePwMgr:
        async def __aenter__(self) -> _FakePw:
            return _FakePw()

        async def __aexit__(self, *args: Any) -> None:
            return None

    # 1a. Fresh non-existent profile dir: launch_if_needed=True must NOT launch Edge!
    fresh_dir = tmp_path / "fresh_profile"
    mgr_fresh = SharedBrowserManager(
        WatchConfig(browser_user_data_dir=str(fresh_dir), browser_idle_close_s=0.0),
        playwright_factory=_FakePwMgr,
    )
    assert await mgr_fresh.check_login_session(launch_if_needed=True) is False
    assert launch_count == 0
    await mgr_fresh.close()

    # 1b. Persisted profile dir with saved sessionid: cold-start launch recovers login!
    persisted_dir = tmp_path / "persisted_profile"
    (persisted_dir / "Default").mkdir(parents=True)
    saved_cookies[:] = [{"name": "sessionid", "value": "persisted_sess_999"}]

    mgr_persisted = SharedBrowserManager(
        WatchConfig(browser_user_data_dir=str(persisted_dir), browser_idle_close_s=0.0),
        playwright_factory=_FakePwMgr,
    )
    try:
        # Default launch_if_needed=False stays non-launching
        assert await mgr_persisted.check_login_session() is False
        assert launch_count == 0

        # Cold-start launch_if_needed=True opens context and restores is_logged_in=True!
        assert await mgr_persisted.check_login_session(launch_if_needed=True) is True
        assert launch_count == 1
        assert mgr_persisted.is_logged_in is True
        assert mgr_persisted.is_closed() is False

        # 2. Empty self_uid fails closed (returns []) so bot never echoes its own replies!
        dm = DouyinDmClient(mgr_persisted)
        dm.conv_cache["好友小明"] = ("0:1:10001:20002", 777888)
        msgs = await dm.poll_conversation("好友小明", since_server_id=0, decrypt_images=False)
        assert msgs == []
        await dm.close()
    finally:
        await mgr_persisted.close()

    # 1c. Persisted profile with expired (empty) sessionid returns False & schedules idle close
    saved_cookies[:] = [{"name": "sessionid", "value": ""}]
    mgr_expired = SharedBrowserManager(
        WatchConfig(browser_user_data_dir=str(persisted_dir), browser_idle_close_s=60.0),
        playwright_factory=_FakePwMgr,
    )
    try:
        assert await mgr_expired.check_login_session(launch_if_needed=True) is False
        assert mgr_expired._idle_task is not None
    finally:
        await mgr_expired.close()
