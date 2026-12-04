"""Base transport protocol, exceptions, and shared Douyin payload parsers."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from ..models import (
    DouyinAuthor,
    DouyinComment,
    DouyinMedia,
    DouyinRef,
    DouyinStats,
    HealthStatus,
    MediaType,
)
from ..url_parser import is_valid_aweme_id

_HASHTAG_RE = re.compile(r"#([^\s#@]{1,32})")
_NOTE_AWEME_TYPES: frozenset[int] = frozenset((2, 68, 150))


class DouyinTransportError(Exception):
    """Base error for all Douyin transport operations."""


class InvalidDouyinRefError(DouyinTransportError):
    """Raised when a URL or aweme_id cannot be parsed or resolved."""


class DouyinNotFoundError(DouyinTransportError):
    """Raised when a Douyin work is deleted, private, filtered, or unavailable."""


class DouyinIdMismatchError(DouyinTransportError):
    """Raised when returned payload aweme_id does not match the requested aweme_id."""


class DouyinRateLimitError(DouyinTransportError):
    """Raised when Douyin returns an explicit rate-limit / risk-control response."""


class MediaDownloadError(DouyinTransportError):
    """Raised when downloading MP4 or note images fails."""


class MediaTooLargeError(MediaDownloadError):
    """Raised when media exceeds the configured streaming byte limit."""


class CaptchaError(DouyinTransportError):
    """Raised when a CAPTCHA / anti-bot verification page is encountered.

    Callers MUST trip the circuit breaker and NEVER attempt to solve or bypass it.
    """


class LoginWallError(DouyinTransportError):
    """Raised when a login modal blocks access to the requested Douyin resource."""


class BrowserUnavailableError(DouyinTransportError):
    """Raised when the optional Patchright/Edge browser backend is unavailable."""


@runtime_checkable
class DouyinTransport(Protocol):
    """Swappable read-only transport protocol for fetching Douyin works."""

    async def fetch_media(
        self,
        ref_or_id: str | DouyinRef,
        *,
        include_comments: bool = True,
        comment_count: int = 8,
    ) -> DouyinMedia: ...

    async def health_check(self) -> HealthStatus: ...

    async def close(self) -> None: ...


def normalize_play_url(url: str) -> str:
    """Convert watermarked Douyin playback URLs (/playwm/) to clean /play/ URLs."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    if "/playwm/" in cleaned:
        cleaned = cleaned.replace("/playwm/", "/play/")
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    return cleaned


def extract_urls_from_addr(
    addr: Mapping[str, Any] | None,
    *,
    no_watermark: bool = False,
) -> list[str]:
    """Extract deduplicated http(s) URLs from a Douyin url_list container."""
    if not isinstance(addr, Mapping):
        return []
    raw_list = addr.get("url_list")
    if not isinstance(raw_list, list):
        return []
    seen: set[str] = set()
    urls: list[str] = []
    for raw in raw_list:
        if not isinstance(raw, str):
            continue
        url = normalize_play_url(raw) if no_watermark else raw.strip()
        if url.startswith("//"):
            url = "https:" + url
        if url.startswith(("http://", "https://")) and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _pick_best_image_url(image_obj: Mapping[str, Any]) -> str:
    """Pick the most compatible image URL (preferring JPEG/PNG over HEIC/WebP)."""
    candidates: list[str] = []
    for key in ("url_list", "download_url_list"):
        raw = image_obj.get(key)
        if isinstance(raw, list):
            for u in raw:
                if isinstance(u, str) and u.strip().startswith(("http://", "https://")):
                    candidates.append(u.strip())
    if not candidates:
        return ""
    for url in candidates:
        lower = url.lower()
        if any(ext in lower for ext in (".jpg", ".jpeg", ".png")) and "heic" not in lower:
            return url
    for url in candidates:
        lower = url.lower()
        if "heic" not in lower and ".webp" not in lower:
            return url
    return candidates[0]


def _extract_video_tags(item: Mapping[str, Any]) -> list[str]:
    raw_tags = item.get("video_tag") or item.get("video_tags") or []
    tags: list[str] = []
    seen: set[str] = set()
    if isinstance(raw_tags, list):
        for entry in raw_tags:
            name = ""
            if isinstance(entry, Mapping):
                name = str(entry.get("tag_name") or entry.get("name") or "").strip()
            elif isinstance(entry, str):
                name = entry.strip()
            if name and name not in seen:
                seen.add(name)
                tags.append(name)
    return tags


def _extract_hashtags(item: Mapping[str, Any], desc: str) -> list[str]:
    tags: list[str] = []
    seen: set[str] = set()
    text_extra = item.get("text_extra")
    if isinstance(text_extra, list):
        for entry in text_extra:
            if not isinstance(entry, Mapping):
                continue
            name = str(entry.get("hashtag_name") or "").strip().lstrip("#")
            if name and name not in seen:
                seen.add(name)
                tags.append(name)
    if desc:
        for match in _HASHTAG_RE.finditer(desc):
            name = match.group(1).strip()
            if name and name not in seen:
                seen.add(name)
                tags.append(name)
    return tags


def _extract_lowbr_from_bitrate(video: Mapping[str, Any]) -> list[str]:
    bit_rates = video.get("bit_rate")
    if not isinstance(bit_rates, list) or not bit_rates:
        return []
    ranked: list[tuple[int, list[str]]] = []
    for entry in bit_rates:
        if not isinstance(entry, Mapping):
            continue
        urls = extract_urls_from_addr(entry.get("play_addr"), no_watermark=True)
        if not urls:
            continue
        br = entry.get("bit_rate")
        try:
            br_int = int(br) if br is not None else 10**9
        except (TypeError, ValueError):
            br_int = 10**9
        # Prefer H.264 (is_h265 == 0) for universal decoding compatibility.
        is_h265 = 1 if entry.get("is_h265") else 0
        ranked.append((is_h265 * 10**10 + br_int, urls))
    if not ranked:
        return []
    ranked.sort(key=lambda pair: pair[0])
    return ranked[0][1]


def parse_aweme_detail_dict(
    item: Mapping[str, Any],
    *,
    transport_source: str = "http_fast",
    expected_aweme_id: str | None = None,
) -> DouyinMedia:
    """Parse a Douyin aweme_detail / slidesinfo dict into a verified DouyinMedia object."""
    aweme_id = str(item.get("aweme_id") or "").strip()
    if not is_valid_aweme_id(aweme_id):
        raise DouyinNotFoundError(f"Payload missing valid numeric aweme_id: {aweme_id!r}")
    if expected_aweme_id is not None and aweme_id != expected_aweme_id:
        raise DouyinIdMismatchError(
            f"Requested aweme_id={expected_aweme_id} but received aweme_id={aweme_id}"
        )

    raw_images = item.get("images")
    image_urls: list[str] = []
    live_photo_urls: list[str] = []
    if isinstance(raw_images, list):
        for img in raw_images:
            if not isinstance(img, Mapping):
                continue
            picked = _pick_best_image_url(img)
            if picked:
                image_urls.append(picked)
            live_video = img.get("video")
            if isinstance(live_video, Mapping):
                lp_urls = extract_urls_from_addr(
                    live_video.get("play_addr"), no_watermark=True
                )
                if lp_urls:
                    live_photo_urls.append(lp_urls[0])

    try:
        aweme_type = int(item.get("aweme_type") or 0)
    except (TypeError, ValueError):
        aweme_type = 0
    media_type: MediaType = (
        "note" if (image_urls or aweme_type in _NOTE_AWEME_TYPES) else "video"
    )

    video = item.get("video") if isinstance(item.get("video"), Mapping) else {}
    play_urls_lowbr = extract_urls_from_addr(
        video.get("play_addr_lowbr"), no_watermark=True
    )
    if not play_urls_lowbr:
        play_urls_lowbr = _extract_lowbr_from_bitrate(video)
    play_urls = extract_urls_from_addr(video.get("play_addr"), no_watermark=True)

    cover_candidates = (
        extract_urls_from_addr(video.get("cover"))
        or extract_urls_from_addr(video.get("origin_cover"))
        or image_urls
    )
    cover_url = cover_candidates[0] if cover_candidates else ""

    raw_duration = item.get("duration")
    video_duration = video.get("duration")
    duration_ms = 0
    for candidate_dur in (video_duration, raw_duration):
        try:
            parsed_dur = int(candidate_dur or 0)
        except (TypeError, ValueError):
            parsed_dur = 0
        if parsed_dur > duration_ms:
            duration_ms = parsed_dur

    author_raw = item.get("author") if isinstance(item.get("author"), Mapping) else {}
    avatar_urls = extract_urls_from_addr(
        author_raw.get("avatar_thumb") or author_raw.get("avatar_medium")
    )
    author = DouyinAuthor(
        uid=str(author_raw.get("uid") or ""),
        sec_uid=str(author_raw.get("sec_uid") or ""),
        nickname=str(author_raw.get("nickname") or ""),
        unique_id=str(author_raw.get("unique_id") or author_raw.get("short_id") or ""),
        signature=str(author_raw.get("signature") or ""),
        avatar_url=avatar_urls[0] if avatar_urls else "",
    )

    stats_raw = (
        item.get("statistics") if isinstance(item.get("statistics"), Mapping) else {}
    )
    stats = DouyinStats.from_dict(stats_raw)

    music_raw = item.get("music") if isinstance(item.get("music"), Mapping) else {}
    music_title = str(music_raw.get("title") or "").strip()
    music_author = str(music_raw.get("author") or "").strip()

    desc = str(item.get("desc") or "").strip()
    caption = str(item.get("caption") or "").strip()
    share_url = str(item.get("share_url") or "").strip()
    if not share_url:
        kind = "note" if media_type == "note" else "video"
        share_url = f"https://www.douyin.com/{kind}/{aweme_id}"

    raw_chapters = item.get("chapter_list")
    chapters = (
        [dict(ch) for ch in raw_chapters if isinstance(ch, Mapping)]
        if isinstance(raw_chapters, list)
        else []
    )

    try:
        create_time = int(item.get("create_time") or 0)
    except (TypeError, ValueError):
        create_time = 0

    return DouyinMedia(
        aweme_id=aweme_id,
        media_type=media_type,
        desc=desc,
        caption=caption,
        share_url=share_url,
        create_time=create_time,
        duration_ms=duration_ms,
        author=author,
        stats=stats,
        tags=_extract_hashtags(item, desc or caption),
        video_tags=_extract_video_tags(item),
        music_title=music_title,
        music_author=music_author,
        cover_url=cover_url,
        play_urls=play_urls,
        play_urls_lowbr=play_urls_lowbr,
        image_urls=image_urls,
        live_photo_urls=live_photo_urls,
        chapters=chapters,
        transport_source=transport_source,
    )


def parse_comment_dict(item: Mapping[str, Any]) -> DouyinComment | None:
    """Parse a single Douyin comment JSON object."""
    text = str(item.get("text") or "").strip()
    if not text:
        return None
    cid = str(item.get("cid") or "")
    user = item.get("user") if isinstance(item.get("user"), Mapping) else {}
    author_name = str(user.get("nickname") or "").strip()
    try:
        digg_count = int(item.get("digg_count") or 0)
    except (TypeError, ValueError):
        digg_count = 0
    try:
        create_time = int(item.get("create_time") or 0)
    except (TypeError, ValueError):
        create_time = 0
    try:
        reply_total = int(item.get("reply_comment_total") or 0)
    except (TypeError, ValueError):
        reply_total = 0
    return DouyinComment(
        cid=cid,
        text=text,
        author_name=author_name,
        digg_count=digg_count,
        create_time=create_time,
        ip_label=str(item.get("ip_label") or "").strip(),
        reply_comment_total=reply_total,
    )


def parse_router_data_html(
    html_text: str,
    *,
    expected_aweme_id: str | None = None,
) -> DouyinMedia | None:
    """Extract DouyinMedia from mobile share HTML window._ROUTER_DATA fallback."""
    if not html_text:
        return None
    marker = "window._ROUTER_DATA"
    idx = html_text.find(marker)
    if idx < 0:
        return None
    brace_idx = html_text.find("{", idx)
    if brace_idx < 0:
        return None
    decoder = json.JSONDecoder()
    try:
        payload, _ = decoder.raw_decode(html_text, brace_idx)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    loader_data = payload.get("loaderData")
    if not isinstance(loader_data, Mapping):
        return None

    for page_val in loader_data.values():
        if not isinstance(page_val, Mapping):
            continue
        for res_key in ("videoInfoRes", "noteInfoRes"):
            info_res = page_val.get(res_key)
            if not isinstance(info_res, Mapping):
                continue
            item_list = info_res.get("item_list")
            if isinstance(item_list, list) and item_list:
                first = item_list[0]
                if isinstance(first, Mapping):
                    return parse_aweme_detail_dict(
                        first,
                        transport_source="http_router_data",
                        expected_aweme_id=expected_aweme_id,
                    )
    return None
