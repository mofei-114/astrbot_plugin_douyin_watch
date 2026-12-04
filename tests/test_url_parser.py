"""Unit tests for douyin_watch.url_parser."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pytest

from douyin_watch.url_parser import (
    UrlDebounceCache,
    extract_douyin_refs_from_event,
    extract_douyin_refs_from_json_card,
    extract_douyin_refs_from_text,
    is_valid_aweme_id,
    parse_douyin_url,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class _JsonSeg:
    data: Any


@dataclass
class _ShareSeg:
    url: str
    title: str = ""
    content: str = ""


@dataclass
class _PlainSeg:
    text: str


@dataclass
class _ReplySeg:
    message_str: str = ""
    chain: list[Any] = field(default_factory=list)


@dataclass
class _MsgObj:
    message: list[Any] = field(default_factory=list)
    message_str: str = ""


@dataclass
class _FakeEvent:
    message_str: str = ""
    message_obj: _MsgObj | None = None


# Give segment classes AstrBot-like names for duck-typing checks.
_JsonSeg.__name__ = "Json"
_ShareSeg.__name__ = "Share"
_PlainSeg.__name__ = "Plain"
_ReplySeg.__name__ = "Reply"


def test_is_valid_aweme_id() -> None:
    assert is_valid_aweme_id("7660875690212492466")
    assert is_valid_aweme_id("6914948781100338440")
    assert not is_valid_aweme_id("")
    assert not is_valid_aweme_id(None)
    assert not is_valid_aweme_id("12345")
    assert not is_valid_aweme_id("766087569021249246a")
    assert not is_valid_aweme_id("7660875690212492466123456")


@pytest.mark.parametrize(
    ("url", "expected_id", "expected_hint"),
    [
        ("https://www.douyin.com/video/7660875690212492466", "7660875690212492466", "video"),
        ("https://m.douyin.com/note/7312345678901234567?foo=1", "7312345678901234567", "note"),
        ("https://www.iesdouyin.com/share/video/6914948781100338440/", "6914948781100338440", "video"),
        ("https://www.iesdouyin.com/share/note/7312345678901234567/", "7312345678901234567", "note"),
        ("https://www.iesdouyin.com/share/slides/7312345678901234567/", "7312345678901234567", "note"),
        ("https://www.douyin.com/discover?modal_id=7660875690212492466", "7660875690212492466", "video"),
        ("https://jingxuan.douyin.com/jx?modal_id=6918273131559881997", "6918273131559881997", "video"),
        ("https://v.douyin.com/L4NpDJ6/", None, "unknown"),
        ("https://jx.douyin.com/abc12345/", None, "unknown"),
    ],
)
def test_parse_douyin_url_variants(
    url: str, expected_id: str | None, expected_hint: str
) -> None:
    ref = parse_douyin_url(url)
    assert ref is not None
    assert ref.aweme_id == expected_id
    assert ref.media_hint == expected_hint


def test_parse_douyin_url_rejects_non_douyin() -> None:
    assert parse_douyin_url("https://www.bilibili.com/video/BV1xx411c7mD") is None
    assert parse_douyin_url("https://evil-douyin.com/video/7660875690212492466") is None
    assert parse_douyin_url("https://www.douyin.com/") is None


def test_extract_from_share_copy_with_chinese_punctuation() -> None:
    share_copy = (
        "3.89 复制打开抖音，看看【测试小猫】的作品 https://v.douyin.com/L4NpDJ6/，"
        "还有这个 https://www.douyin.com/video/7660875690212492466】快来！"
    )
    refs = extract_douyin_refs_from_text(share_copy)
    assert len(refs) == 2
    assert refs[0].raw_url == "https://v.douyin.com/L4NpDJ6/"
    assert refs[0].is_short_link
    assert refs[1].aweme_id == "7660875690212492466"
    assert refs[1].media_hint == "video"


def test_extract_from_qq_mini_program_json_card() -> None:
    card = {
        "app": "com.tencent.structmsg",
        "prompt": "[分享]超可爱的橘猫",
        "meta": {
            "detail_1": {
                "title": "抖音短视频",
                "desc": "超可爱的橘猫打呼噜",
                "qqdocurl": "https:\\/\\/v.douyin.com\\/L4FJNR3\\/?utm_source=qq&amp;a=1",
                "preview": "https://p3-sign.douyinpic.com/cover.jpg",
            }
        },
    }
    refs = extract_douyin_refs_from_json_card(json.dumps(card, ensure_ascii=False))
    assert len(refs) == 1
    assert refs[0].raw_url == "https://v.douyin.com/L4FJNR3/?utm_source=qq&a=1"
    assert refs[0].source == "qq_json"
    assert refs[0].title_hint == "抖音短视频"


def test_extract_from_double_encoded_qq_json_and_cq_code() -> None:
    inner = json.dumps(
        {
            "meta": {
                "news": {
                    "title": "探店vlog",
                    "jumpUrl": "https://www.douyin.com/note/7312345678901234567",
                }
            }
        },
        ensure_ascii=False,
    )
    wrapped = {"data": inner}
    refs = extract_douyin_refs_from_json_card(wrapped)
    assert len(refs) == 1
    assert refs[0].aweme_id == "7312345678901234567"
    assert refs[0].media_hint == "note"
    assert refs[0].title_hint == "探店vlog"

    cq_text = (
        '[CQ:json,data={"meta":{"news":{"targetUrl":"https://www.douyin.com/video/6914948781100338440"&#44;"title":"测试"}}}]'
    )
    cq_refs = extract_douyin_refs_from_text(cq_text)
    assert len(cq_refs) == 1
    assert cq_refs[0].aweme_id == "6914948781100338440"


def test_extract_from_astrbot_event_duck_typing() -> None:
    card_str = json.dumps(
        {
            "meta": {
                "detail_1": {
                    "desc": "周末露营",
                    "qqdocurl": "https://v.douyin.com/L4NpDJ6/",
                }
            }
        },
        ensure_ascii=False,
    )
    event = _FakeEvent(
        message_str="你看这个视频 https://www.douyin.com/video/7660875690212492466",
        message_obj=_MsgObj(
            message=[
                _PlainSeg(text="你看这个视频 https://www.douyin.com/video/7660875690212492466"),
                _JsonSeg(data=card_str),
                _ShareSeg(
                    url="https://www.iesdouyin.com/share/note/7312345678901234567/",
                    title="图集分享",
                ),
                _ReplySeg(
                    chain=[_PlainSeg(text="https://www.douyin.com/video/7660875690212492466")]
                ),
            ]
        ),
    )
    refs = extract_douyin_refs_from_event(event)
    assert len(refs) == 3
    ids_and_urls = [(r.aweme_id, r.raw_url, r.source) for r in refs]
    assert ids_and_urls[0] == ("7660875690212492466", "https://www.douyin.com/video/7660875690212492466", "text")
    assert ids_and_urls[1] == (None, "https://v.douyin.com/L4NpDJ6/", "qq_json")
    assert ids_and_urls[2][0] == "7312345678901234567"
    assert ids_and_urls[2][2] == "share_card"


def test_debounce_cache_ttl_and_scoping() -> None:
    clock = _FakeClock(500.0)
    cache = UrlDebounceCache(ttl_seconds=10.0, clock=clock)

    assert cache.check_and_mark("aweme:1", scope="qq:1") is False
    assert cache.check_and_mark("aweme:1", scope="qq:1") is True
    assert cache.is_recent("aweme:1", scope="qq:1") is True
    # Different scope is independent.
    assert cache.check_and_mark("aweme:1", scope="qq:2") is False

    clock.advance(10.1)
    assert cache.is_recent("aweme:1", scope="qq:1") is False
    assert cache.check_and_mark("aweme:1", scope="qq:1") is False
