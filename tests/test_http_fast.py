"""Unit tests for douyin_watch.transport (http_fast + browser_xhr)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from douyin_watch.models import WatchConfig
from douyin_watch.transport.base import (
    BrowserUnavailableError,
    CaptchaError,
    DouyinIdMismatchError,
    DouyinNotFoundError,
    LoginWallError,
    MediaTooLargeError,
    normalize_play_url,
)
from douyin_watch.transport.browser_xhr import (
    XHR_COMMENT_PATH,
    XHR_DETAIL_PATH,
    XHR_FEED_PATH,
    XHR_SEARCH_PATH,
    BrowserXhrTransport,
    detect_block_signal,
    extract_detail_from_xhr_payloads,
)
from douyin_watch.transport.http_fast import HttpFastTransport

SAMPLE_VIDEO_ID = "7660875690212492466"
SAMPLE_NOTE_ID = "7312345678901234567"


def _sample_aweme_dict(aweme_id: str = SAMPLE_VIDEO_ID, *, is_note: bool = False) -> dict[str, Any]:
    if is_note:
        return {
            "aweme_id": aweme_id,
            "aweme_type": 68,
            "desc": "周末拍照图集 #摄影 #胶片",
            "duration": 0,
            "author": {"uid": "u1", "nickname": "胶片日记"},
            "statistics": {"digg_count": 321, "comment_count": 12},
            "music": {"title": "温柔晚风", "author": "独立乐队"},
            "images": [
                {"url_list": ["https://cdn.example.com/img1.jpg"]},
                {"url_list": ["https://cdn.example.com/img2.jpg"]},
                {"url_list": ["https://cdn.example.com/img3.jpg"]},
            ],
        }
    return {
        "aweme_id": aweme_id,
        "aweme_type": 0,
        "desc": "橘猫打呼噜实拍 #萌宠",
        "duration": 15400,
        "author": {"uid": "u2", "nickname": "养猫人"},
        "statistics": {"digg_count": 8888, "comment_count": 102},
        "text_extra": [{"hashtag_name": "萌宠"}],
        "video_tag": [{"tag_name": "动物"}, {"tag_name": "猫"}],
        "music": {"title": "原声-养猫人", "author": "养猫人"},
        "video": {
            "duration": 15400,
            "play_addr_lowbr": {
                "url_list": ["https://cdn.example.com/video/playwm/?video_id=low1"]
            },
            "play_addr": {
                "url_list": ["https://cdn.example.com/video/playwm/?video_id=hd1"]
            },
            "cover": {"url_list": ["https://cdn.example.com/cover.jpg"]},
        },
    }


def test_normalize_play_url() -> None:
    assert (
        normalize_play_url("https://aweme.snssdk.com/aweme/v1/playwm/?video_id=abc")
        == "https://aweme.snssdk.com/aweme/v1/play/?video_id=abc"
    )
    assert normalize_play_url("//cdn.example.com/a.mp4") == "https://cdn.example.com/a.mp4"


@pytest.mark.asyncio
async def test_slidesinfo_queries_without_request_source_200_first() -> None:
    seen_queries: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "v.douyin.com" in request.url.host:
            return httpx.Response(
                302,
                headers={"location": f"https://www.iesdouyin.com/share/video/{SAMPLE_VIDEO_ID}/"},
            )
        if "iesdouyin.com/share/video/" in str(request.url):
            return httpx.Response(200, text="<html></html>")
        if "/aweme/slidesinfo/" in request.url.path:
            params = dict(request.url.params)
            seen_queries.append(params)
            if "request_source" in params:
                return httpx.Response(
                    200,
                    json={"aweme_details": None, "filter_list": [{"reason": 8}]},
                )
            return httpx.Response(
                200, json={"status_code": 0, "aweme_details": [_sample_aweme_dict()]}
            )
        if "/comment/list/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "status_code": 0,
                    "comments": [
                        {
                            "cid": "c1",
                            "text": "太可爱了想吸猫",
                            "digg_count": 55,
                            "user": {"nickname": "路人甲"},
                        }
                    ],
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True
    ) as client:
        transport = HttpFastTransport(client=client)
        media = await transport.fetch_media("https://v.douyin.com/L4NpDJ6/")

    assert len(seen_queries) == 1
    assert "request_source" not in seen_queries[0]
    assert seen_queries[0]["aweme_ids"] == f"[{SAMPLE_VIDEO_ID}]"
    assert media.aweme_id == SAMPLE_VIDEO_ID
    assert media.media_type == "video"
    assert media.play_urls_lowbr == ["https://cdn.example.com/video/play/?video_id=low1"]
    assert media.play_urls == ["https://cdn.example.com/video/play/?video_id=hd1"]
    assert len(media.comments) == 1 and media.comments[0].text == "太可爱了想吸猫"
    assert "猫" in media.all_tags()


@pytest.mark.asyncio
async def test_slidesinfo_retries_with_request_source_200_for_note_or_filtered() -> None:
    seen_queries: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/aweme/slidesinfo/" in request.url.path:
            params = dict(request.url.params)
            seen_queries.append(params)
            if params.get("request_source") == "200":
                return httpx.Response(
                    200,
                    json={
                        "status_code": 0,
                        "aweme_details": [_sample_aweme_dict(SAMPLE_NOTE_ID, is_note=True)],
                    },
                )
            return httpx.Response(
                200,
                json={"status_code": 0, "aweme_details": None, "filter_list": [{"reason": 8}]},
            )
        return httpx.Response(200, json={"comments": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = HttpFastTransport(client=client)
        media = await transport.fetch_media(
            f"https://www.douyin.com/note/{SAMPLE_NOTE_ID}", include_comments=False
        )

    assert len(seen_queries) == 2
    assert "request_source" not in seen_queries[0]
    assert seen_queries[1].get("request_source") == "200"
    assert media.media_type == "note"
    assert len(media.image_urls) == 3


@pytest.mark.asyncio
async def test_slidesinfo_id_mismatch_raises_and_router_data_fallback_works() -> None:
    # 1. Mismatch raises DouyinIdMismatchError
    def mismatch_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"aweme_details": [_sample_aweme_dict("9999999999999999999")]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(mismatch_handler)) as client:
        transport = HttpFastTransport(client=client)
        with pytest.raises(DouyinIdMismatchError):
            await transport.fetch_slidesinfo(SAMPLE_VIDEO_ID)

    # 2. Both slidesinfo calls empty -> _ROUTER_DATA HTML fallback succeeds
    router_payload = {
        "loaderData": {
            "video_(id)/page": {
                "videoInfoRes": {"item_list": [_sample_aweme_dict(SAMPLE_VIDEO_ID)]}
            }
        }
    }
    html_page = f"<html><script>window._ROUTER_DATA = {json.dumps(router_payload)};</script></html>"

    def router_handler(request: httpx.Request) -> httpx.Response:
        if "/aweme/slidesinfo/" in request.url.path:
            return httpx.Response(200, json={"aweme_details": None, "filter_list": []})
        if "/share/video/" in request.url.path:
            return httpx.Response(200, text=html_page)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(router_handler)) as client:
        transport = HttpFastTransport(client=client)
        media = await transport.fetch_slidesinfo(SAMPLE_VIDEO_ID)
        assert media.transport_source == "http_router_data"
        assert media.aweme_id == SAMPLE_VIDEO_ID


@pytest.mark.asyncio
async def test_hot_search_fallback_and_download_caps(tmp_path: Path) -> None:
    download_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url_s = str(request.url)
        if "hot/search/list" in url_s:
            return httpx.Response(503)
        if "billboard/word" in url_s:
            return httpx.Response(
                200,
                json={
                    "word_list": [
                        {"word": "春季赏花", "hot_value": 9_500_000, "group_id": "123456"},
                        {"word": "猫咪表情包", "hot_value": 7_100_000, "group_id": "234567"},
                    ]
                },
            )
        if "video_id=low1" in url_s:
            download_calls.append("low1")
            return httpx.Response(
                200,
                headers={"content-type": "video/mp4"},
                content=b"\x00\x00\x00\x18ftypisom" + b"A" * 4096,
            )
        if "video_id=huge" in url_s:
            return httpx.Response(
                200,
                headers={"content-type": "video/mp4"},
                content=b"X" * 20_000,
            )
        if "/img" in url_s:
            return httpx.Response(
                200,
                headers={"content-type": "image/jpeg"},
                content=b"\xff\xd8\xff" + b"J" * 512,
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = HttpFastTransport(WatchConfig(max_note_images=2), client=client)

        topics = await transport.fetch_hot_search(limit=5)
        assert len(topics) == 2 and topics[0].word == "春季赏花"

        # Prefer lowbr
        media = await _media_from_sample(SAMPLE_VIDEO_ID)
        dst = await transport.download_video(media, tmp_path / "ok.mp4", max_bytes=10_000)
        assert dst.is_file() and download_calls == ["low1"]

        # Exceeding max_bytes cleans up partial file and raises MediaTooLargeError
        huge_media = await _media_from_sample(SAMPLE_VIDEO_ID)
        huge_media.play_urls_lowbr = ["https://cdn.example.com/video/play/?video_id=huge"]
        huge_dst = tmp_path / "huge.mp4"
        with pytest.raises(MediaTooLargeError):
            await transport.download_video(huge_media, huge_dst, max_bytes=5_000)
        assert not huge_dst.exists()

        # Note images respect max_note_images=2
        note_media = await _media_from_sample(SAMPLE_NOTE_ID, is_note=True)
        imgs = await transport.download_note_images(note_media, tmp_path / "imgs")
        assert len(imgs) == 2 and all(p.is_file() for p in imgs)


async def _media_from_sample(aweme_id: str, *, is_note: bool = False):
    from douyin_watch.transport.base import parse_aweme_detail_dict

    return parse_aweme_detail_dict(_sample_aweme_dict(aweme_id, is_note=is_note))


# ------------------------------------------------------------------
# BrowserXhrTransport Unit Tests (Mocked Patchright + Guardrails)
# ------------------------------------------------------------------


def test_detect_block_signal_and_detail_mismatch() -> None:
    kind, _ = detect_block_signal(url="https://rmc.bytedance.com/verifycenter/captcha")
    assert kind == "captcha"

    kind2, _ = detect_block_signal(
        url="https://www.douyin.com/video/123",
        text_snippet="请先登录后即可查看完整内容",
        has_valid_payload=False,
    )
    assert kind2 == "login_wall"

    # Login banner present alongside valid XHR payload should NOT false-positive.
    kind3, _ = detect_block_signal(
        url="https://www.douyin.com/video/123",
        text_snippet="扫码登录抖音",
        has_valid_payload=True,
    )
    assert kind3 is None

    # Silent feed fallback mismatch raises DouyinIdMismatchError.
    with pytest.raises(DouyinIdMismatchError):
        extract_detail_from_xhr_payloads(
            [{"aweme_detail": _sample_aweme_dict("9999999999999999999")}],
            expected_aweme_id=SAMPLE_VIDEO_ID,
        )


@pytest.mark.asyncio
async def test_browser_xhr_graceful_missing_patchright_and_mocked_xhr(tmp_path: Path) -> None:
    # 1. Explicit BrowserUnavailableError when patchright factory fails
    def _missing_pw() -> Any:
        raise BrowserUnavailableError("patchright not installed")

    t_missing = BrowserXhrTransport(
        WatchConfig(browser_user_data_dir=str(tmp_path / "p1")),
        playwright_factory=_missing_pw,
    )
    health = await t_missing.health_check()
    assert health.ok is False and "patchright" in health.message

    # 2. Mocked Patchright XHR interception for detail + feed + search + captcha
    class _FakeResp:
        def __init__(self, url: str, data: dict[str, Any], status: int = 200) -> None:
            self.url = url
            self._data = data
            self.status = status

        async def json(self) -> dict[str, Any]:
            return self._data

    class _FakeMouse:
        async def wheel(self, x: int, y: int) -> None:
            return None

    class _FakePage:
        def __init__(self, script_responses: list[_FakeResp], *, page_url: str = "") -> None:
            self._handlers: dict[str, list[Any]] = {}
            self._responses = script_responses
            self.url = page_url
            self.mouse = _FakeMouse()
            self.closed = False

        def on(self, event: str, fn: Any) -> None:
            self._handlers.setdefault(event, []).append(fn)

        async def goto(self, url: str, **kwargs: Any) -> None:
            if not self.url:
                self.url = url
            for resp in self._responses:
                for fn in self._handlers.get("response", []):
                    fn(resp)
            await asyncio.sleep(0.01)

        async def title(self) -> str:
            return "抖音"

        async def evaluate(self, script: str) -> str:
            return ""

        async def close(self) -> None:
            self.closed = True

    queued_pages: list[_FakePage] = []
    launch_count = 0

    class _FakeContext:
        async def new_page(self) -> _FakePage:
            return queued_pages.pop(0)

        async def close(self) -> None:
            return None

    class _FakeChromium:
        async def launch_persistent_context(self, **kwargs: Any) -> _FakeContext:
            nonlocal launch_count
            launch_count += 1
            return _FakeContext()

    class _FakePw:
        chromium = _FakeChromium()

    class _FakePwMgr:
        async def __aenter__(self) -> _FakePw:
            return _FakePw()

        async def __aexit__(self, *args: Any) -> None:
            return None

    transport = BrowserXhrTransport(
        WatchConfig(
            browser_user_data_dir=str(tmp_path / "edge_profile"),
            browser_idle_close_s=60.0,
            browser_max_runs_before_restart=2,
            browser_xhr_wait_s=1.0,
        ),
        playwright_factory=_FakePwMgr,
    )

    try:
        # Detail + comments XHR
        queued_pages.append(
            _FakePage(
                [
                    _FakeResp(
                        f"https://www.douyin.com{XHR_DETAIL_PATH}?aweme_id={SAMPLE_VIDEO_ID}",
                        {"aweme_detail": _sample_aweme_dict(SAMPLE_VIDEO_ID)},
                    ),
                    _FakeResp(
                        f"https://www.douyin.com{XHR_COMMENT_PATH}?aweme_id={SAMPLE_VIDEO_ID}",
                        {
                            "comments": [
                                {"cid": "x1", "text": "笑死我了", "user": {"nickname": "网友A"}}
                            ]
                        },
                    ),
                ]
            )
        )
        media = await transport.fetch_detail(SAMPLE_VIDEO_ID)
        assert media.aweme_id == SAMPLE_VIDEO_ID
        assert media.transport_source == "browser_xhr"
        assert len(media.comments) == 1 and media.comments[0].text == "笑死我了"

        # Feed XHR
        queued_pages.append(
            _FakePage(
                [
                    _FakeResp(
                        f"https://www.douyin.com{XHR_FEED_PATH}",
                        {"aweme_list": [_sample_aweme_dict(SAMPLE_VIDEO_ID)]},
                    )
                ]
            )
        )
        feed_items = await transport.browse_feed(limit=5)
        assert len(feed_items) == 1 and feed_items[0].source_channel == "feed"

        # Run 3 triggers periodic restart (max_runs_before_restart=2) + Search XHR
        queued_pages.append(
            _FakePage(
                [
                    _FakeResp(
                        f"https://www.douyin.com{XHR_SEARCH_PATH}",
                        {"data": [{"aweme_info": _sample_aweme_dict(SAMPLE_VIDEO_ID)}]},
                    )
                ]
            )
        )
        search_items = await transport.search_videos("橘猫", limit=5)
        assert len(search_items) == 1 and search_items[0].keyword == "橘猫"
        assert launch_count == 2  # Restarted cleanly after 2 runs!

        # Captcha URL immediately raises CaptchaError (never bypasses)
        queued_pages.append(
            _FakePage(
                [_FakeResp("https://rmc.bytedance.com/verifycenter/captcha", {})],
            )
        )
        with pytest.raises(CaptchaError):
            await transport.browse_feed(limit=3)
    finally:
        await transport.close()
