"""Pure async HTTP fast-path transport for Douyin single links, comments, hot search, and media."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from ..models import DouyinComment, DouyinMedia, DouyinRef, HealthStatus, HotTopic, WatchConfig
from ..url_parser import is_valid_aweme_id, parse_douyin_url
from .base import (
    DouyinIdMismatchError,
    DouyinNotFoundError,
    DouyinRateLimitError,
    DouyinTransportError,
    InvalidDouyinRefError,
    MediaDownloadError,
    MediaTooLargeError,
    parse_aweme_detail_dict,
    parse_comment_dict,
    parse_router_data_html,
)

logger = logging.getLogger(__name__)

MOBILE_SAFARI_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) "
    "Version/17.5 Mobile/15E148 Safari/604.1"
)

SLIDESINFO_URL = "https://www.iesdouyin.com/web/api/v2/aweme/slidesinfo/"
COMMENT_LIST_URL = "https://www.iesdouyin.com/web/api/v2/comment/list/"
HOT_SEARCH_PRIMARY_URL = "https://www.douyin.com/aweme/v1/web/hot/search/list/"
HOT_SEARCH_FALLBACK_URL = "https://www.iesdouyin.com/web/api/v2/hotsearch/billboard/word/"
SHARE_VIDEO_URL_TMPL = "https://www.iesdouyin.com/share/video/{aweme_id}/"
SHARE_NOTE_URL_TMPL = "https://www.iesdouyin.com/share/note/{aweme_id}/"

_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": MOBILE_SAFARI_UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.iesdouyin.com/",
}


def _guess_image_ext(url: str, content_type: str) -> str:
    ct = (content_type or "").lower()
    if "png" in ct:
        return ".png"
    if "webp" in ct:
        return ".webp"
    if "jpeg" in ct or "jpg" in ct:
        return ".jpg"
    lower_url = url.lower().split("?", 1)[0]
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        if lower_url.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    return ".jpg"


class HttpFastTransport:
    """Zero-cookie, zero-browser async HTTP transport grounded in live Douyin endpoints."""

    def __init__(
        self,
        config: WatchConfig | None = None,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or WatchConfig()
        self._client: httpx.AsyncClient | None = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                headers=dict(_DEFAULT_HEADERS),
                follow_redirects=True,
                timeout=httpx.Timeout(
                    connect=min(10.0, self.config.http_timeout_s),
                    read=self.config.http_timeout_s,
                    write=self.config.http_timeout_s,
                    pool=self.config.http_timeout_s,
                ),
            )
            self._owns_client = True
        return self._client

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> HttpFastTransport:
        self._get_client()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Link Resolution
    # ------------------------------------------------------------------

    async def resolve_ref(self, ref_or_url: str | DouyinRef) -> DouyinRef:
        """Resolve a DouyinRef, raw URL, or numeric aweme_id into a canonical DouyinRef."""
        if isinstance(ref_or_url, DouyinRef):
            ref = ref_or_url
        else:
            raw = str(ref_or_url or "").strip()
            if is_valid_aweme_id(raw):
                return DouyinRef(
                    raw_url=f"https://www.douyin.com/video/{raw}",
                    aweme_id=raw,
                    media_hint="unknown",
                    source="id",
                )
            parsed = parse_douyin_url(raw)
            if parsed is None:
                raise InvalidDouyinRefError(f"Unsupported Douyin URL or ID: {raw!r}")
            ref = parsed

        if ref.aweme_id and is_valid_aweme_id(ref.aweme_id):
            return ref

        client = self._get_client()
        try:
            async with client.stream(
                "GET",
                ref.raw_url,
                headers={"User-Agent": MOBILE_SAFARI_UA, "Accept": "text/html,*/*"},
                follow_redirects=True,
                timeout=self.config.http_timeout_s,
            ) as resp:
                candidate_urls = [str(resp.url)] + [
                    str(h.url) for h in reversed(resp.history)
                ]
                for loc_resp in (resp, *reversed(resp.history)):
                    loc = loc_resp.headers.get("location")
                    if loc:
                        candidate_urls.append(loc)
        except httpx.HTTPError as exc:
            raise DouyinTransportError(
                f"Failed to resolve Douyin short link {ref.raw_url}: {exc}"
            ) from exc

        for url in candidate_urls:
            resolved = parse_douyin_url(
                url, source=ref.source, title_hint=ref.title_hint
            )
            if resolved is not None and resolved.aweme_id:
                return resolved

        raise InvalidDouyinRefError(
            f"Short link {ref.raw_url} did not resolve to a valid numeric aweme_id "
            f"(final URL: {candidate_urls[0] if candidate_urls else 'unknown'})"
        )

    # ------------------------------------------------------------------
    # SlidesInfo + _ROUTER_DATA Fallback
    # ------------------------------------------------------------------

    async def _query_slidesinfo_once(
        self,
        aweme_id: str,
        *,
        with_request_source: bool,
    ) -> tuple[dict[str, Any] | None, list[Any]]:
        client = self._get_client()
        params: dict[str, str] = {"aweme_ids": f"[{aweme_id}]"}
        if with_request_source:
            params["request_source"] = "200"

        try:
            resp = await client.get(
                SLIDESINFO_URL,
                params=params,
                headers={
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Accept": "application/json, text/plain, */*",
                    "Referer": f"https://www.iesdouyin.com/share/video/{aweme_id}/",
                },
                timeout=self.config.http_timeout_s,
            )
        except httpx.HTTPError as exc:
            raise DouyinTransportError(f"slidesinfo request failed: {exc}") from exc

        if resp.status_code == 429:
            raise DouyinRateLimitError("iesdouyin slidesinfo rate-limited (HTTP 429)")
        if resp.status_code >= 400:
            raise DouyinTransportError(
                f"iesdouyin slidesinfo returned HTTP {resp.status_code}"
            )

        try:
            payload = resp.json()
        except ValueError:
            return None, []

        if not isinstance(payload, Mapping):
            return None, []

        filter_list = payload.get("filter_list")
        filters = list(filter_list) if isinstance(filter_list, list) else []
        details = payload.get("aweme_details")
        if isinstance(details, list) and details and isinstance(details[0], Mapping):
            return dict(details[0]), filters
        return None, filters

    async def _fetch_router_data_fallback(
        self,
        aweme_id: str,
        *,
        media_hint: str,
    ) -> DouyinMedia | None:
        client = self._get_client()
        share_url = (
            SHARE_NOTE_URL_TMPL.format(aweme_id=aweme_id)
            if media_hint == "note"
            else SHARE_VIDEO_URL_TMPL.format(aweme_id=aweme_id)
        )
        try:
            resp = await client.get(
                share_url,
                headers={
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Accept": "text/html,application/xhtml+xml,*/*",
                    "Referer": "https://www.iesdouyin.com/",
                },
                timeout=self.config.http_timeout_s,
            )
        except httpx.HTTPError as exc:
            logger.debug("Mobile share HTML fallback failed for %s: %s", aweme_id, exc)
            return None

        if resp.status_code != 200 or not resp.text:
            return None
        return parse_router_data_html(resp.text, expected_aweme_id=aweme_id)

    async def fetch_slidesinfo(
        self,
        aweme_id: str,
        *,
        media_hint: str = "unknown",
    ) -> DouyinMedia:
        """Fetch structured DouyinMedia via iesdouyin slidesinfo + _ROUTER_DATA fallback.

        CRITICAL VERIFIED RULE:
        Always query slidesinfo WITHOUT request_source=200 first (adding request_source=200
        filters regular videos with reason=8!). Only retry WITH request_source=200 if the
        first call returns empty/null aweme_details or filter_list, OR if media_hint is
        'note' and the first call lacked carousel images.
        """
        if not is_valid_aweme_id(aweme_id):
            raise InvalidDouyinRefError(f"Invalid aweme_id: {aweme_id!r}")

        first_item, first_filters = await self._query_slidesinfo_once(
            aweme_id, with_request_source=False
        )
        first_media: DouyinMedia | None = None
        if first_item is not None:
            first_media = parse_aweme_detail_dict(
                first_item,
                transport_source="http_fast",
                expected_aweme_id=aweme_id,
            )
            # If we got a complete video (or note with images) and no filter error, we are done.
            if not first_filters and (
                media_hint != "note" or first_media.media_type == "note"
            ):
                return first_media

        should_retry_rs200 = (
            first_item is None
            or bool(first_filters)
            or (media_hint == "note" and (first_media is None or not first_media.image_urls))
        )
        if should_retry_rs200:
            second_item, _second_filters = await self._query_slidesinfo_once(
                aweme_id, with_request_source=True
            )
            if second_item is not None:
                return parse_aweme_detail_dict(
                    second_item,
                    transport_source="http_fast",
                    expected_aweme_id=aweme_id,
                )

        if first_media is not None:
            return first_media

        # Final HTTP fallback: mobile share HTML window._ROUTER_DATA
        router_media = await self._fetch_router_data_fallback(
            aweme_id, media_hint=media_hint
        )
        if router_media is not None:
            return router_media

        raise DouyinNotFoundError(
            f"Douyin aweme_id={aweme_id} unavailable via slidesinfo and _ROUTER_DATA "
            f"(filter_list={first_filters!r})"
        )

    # ------------------------------------------------------------------
    # Unauthenticated Comments & Hot Search
    # ------------------------------------------------------------------

    async def fetch_comments(
        self,
        aweme_id: str,
        *,
        count: int = 8,
        cursor: int = 0,
    ) -> list[DouyinComment]:
        """Fetch top comments unauthenticated via iesdouyin v2 comment/list."""
        if not is_valid_aweme_id(aweme_id) or count <= 0:
            return []
        client = self._get_client()
        try:
            resp = await client.get(
                COMMENT_LIST_URL,
                params={
                    "aweme_id": aweme_id,
                    "cursor": str(max(0, int(cursor))),
                    "count": str(min(50, max(1, int(count)))),
                },
                headers={
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Accept": "application/json, text/plain, */*",
                    "Referer": f"https://www.iesdouyin.com/share/video/{aweme_id}/",
                },
                timeout=self.config.http_timeout_s,
            )
            if resp.status_code != 200:
                return []
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Unauth comment fetch failed for %s: %s", aweme_id, exc)
            return []

        if not isinstance(payload, Mapping):
            return []
        raw_comments = payload.get("comments")
        if not isinstance(raw_comments, list):
            return []
        parsed: list[DouyinComment] = []
        for entry in raw_comments:
            if not isinstance(entry, Mapping):
                continue
            comment = parse_comment_dict(entry)
            if comment is not None:
                parsed.append(comment)
            if len(parsed) >= count:
                break
        return parsed

    async def fetch_hot_search(self, *, limit: int = 20) -> list[HotTopic]:
        """Fetch live Douyin hot-search topics unauthenticated.

        Note: `HotTopic.group_id` is a topic cluster ID, NOT a playable `aweme_id`.
        """
        client = self._get_client()
        endpoints = (
            (
                HOT_SEARCH_PRIMARY_URL,
                {
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Accept": "application/json, text/plain, */*",
                    "Referer": "https://www.douyin.com/",
                },
            ),
            (
                HOT_SEARCH_FALLBACK_URL,
                {
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Accept": "application/json, text/plain, */*",
                    "Referer": "https://www.iesdouyin.com/",
                },
            ),
        )
        last_error: Exception | None = None
        for url, headers in endpoints:
            try:
                resp = await client.get(
                    url, headers=headers, timeout=self.config.http_timeout_s
                )
                if resp.status_code != 200:
                    continue
                payload = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                continue
            if not isinstance(payload, Mapping):
                continue
            data_node = payload.get("data")
            word_list = (
                data_node.get("word_list")
                if isinstance(data_node, Mapping)
                else payload.get("word_list")
            )
            if not isinstance(word_list, list) or not word_list:
                continue

            topics: list[HotTopic] = []
            for idx, entry in enumerate(word_list, start=1):
                if not isinstance(entry, Mapping):
                    continue
                word = str(entry.get("word") or "").strip()
                if not word:
                    continue
                try:
                    hot_val = int(entry.get("hot_value") or 0)
                except (TypeError, ValueError):
                    hot_val = 0
                try:
                    pos = int(entry.get("position") or idx)
                except (TypeError, ValueError):
                    pos = idx
                topics.append(
                    HotTopic(
                        word=word,
                        hot_value=hot_val,
                        position=pos,
                        sentence_id=str(entry.get("sentence_id") or ""),
                        group_id=str(entry.get("group_id") or ""),
                        label=str(entry.get("label") or ""),
                    )
                )
                if len(topics) >= max(1, int(limit)):
                    break
            if topics:
                return topics

        if last_error is not None:
            raise DouyinTransportError(
                f"Failed to fetch Douyin hot search: {last_error}"
            ) from last_error
        return []

    # ------------------------------------------------------------------
    # Unified Media Fetch & Safe Streaming Downloads
    # ------------------------------------------------------------------

    async def fetch_media(
        self,
        ref_or_id: str | DouyinRef,
        *,
        include_comments: bool = True,
        comment_count: int | None = None,
    ) -> DouyinMedia:
        """Resolve link/ID -> fetch slidesinfo (or _ROUTER_DATA) -> optionally attach comments."""
        resolved = await self.resolve_ref(ref_or_id)
        assert resolved.aweme_id is not None
        media = await self.fetch_slidesinfo(
            resolved.aweme_id, media_hint=resolved.media_hint
        )
        if include_comments:
            n = self.config.comment_count if comment_count is None else comment_count
            if n > 0:
                media.comments = await self.fetch_comments(resolved.aweme_id, count=n)
        return media

    async def _stream_download_file(
        self,
        url: str,
        dst_path: Path,
        *,
        max_bytes: int,
        referer: str = "https://www.douyin.com/",
        min_bytes: int = 128,
        reject_html: bool = True,
    ) -> Path:
        client = self._get_client()
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        try:
            async with client.stream(
                "GET",
                url,
                headers={
                    "User-Agent": MOBILE_SAFARI_UA,
                    "Referer": referer,
                    "Accept": "*/*",
                },
                follow_redirects=True,
                timeout=self.config.download_timeout_s,
            ) as resp:
                if resp.status_code != 200:
                    raise MediaDownloadError(
                        f"Media CDN returned HTTP {resp.status_code} for {url}"
                    )
                content_type = (resp.headers.get("content-type") or "").lower()
                if reject_html and "text/html" in content_type:
                    raise MediaDownloadError(
                        f"Media CDN returned HTML instead of binary content ({content_type})"
                    )
                content_length = resp.headers.get("content-length")
                if content_length:
                    try:
                        if int(content_length) > max_bytes:
                            raise MediaTooLargeError(
                                f"Media Content-Length {content_length} exceeds cap {max_bytes}"
                            )
                    except ValueError:
                        pass

                with dst_path.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=65_536):
                        if not chunk:
                            continue
                        written += len(chunk)
                        if written > max_bytes:
                            raise MediaTooLargeError(
                                f"Media stream exceeded cap of {max_bytes} bytes"
                            )
                        fh.write(chunk)
        except Exception:
            try:
                dst_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        if written < min_bytes:
            try:
                dst_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise MediaDownloadError(
                f"Downloaded media too small ({written} bytes < {min_bytes})"
            )
        return dst_path

    async def download_video(
        self,
        media: DouyinMedia,
        dst_path: str | Path,
        *,
        max_bytes: int | None = None,
        prefer_lowbr: bool | None = None,
    ) -> Path:
        """Stream-download a Douyin video preferring play_addr_lowbr with hard byte cap."""
        use_lowbr = self.config.prefer_lowbr if prefer_lowbr is None else prefer_lowbr
        cap = self.config.max_download_bytes if max_bytes is None else max_bytes
        urls = media.preferred_download_urls(prefer_lowbr=use_lowbr)
        if not urls:
            raise MediaDownloadError(
                f"No playable video URLs available for aweme_id={media.aweme_id}"
            )
        target = Path(dst_path)
        last_error: Exception | None = None
        for idx, url in enumerate(urls):
            try:
                return await self._stream_download_file(
                    url,
                    target,
                    max_bytes=cap,
                    referer="https://www.douyin.com/",
                    min_bytes=1024,
                )
            except MediaTooLargeError as exc:
                last_error = exc
                # If low-bitrate stream already exceeds cap, larger streams will too.
                if use_lowbr and idx < len(media.play_urls_lowbr):
                    raise
                continue
            except (MediaDownloadError, httpx.HTTPError) as exc:
                last_error = exc
                continue
        raise MediaDownloadError(
            f"All {len(urls)} video download URLs failed for {media.aweme_id}: {last_error}"
        ) from last_error

    async def download_note_images(
        self,
        media: DouyinMedia,
        out_dir: str | Path,
        *,
        max_images: int | None = None,
        max_bytes_per_image: int = 8_000_000,
    ) -> list[Path]:
        """Download up to max_images carousel images for a Douyin note."""
        limit = self.config.max_note_images if max_images is None else max_images
        if limit <= 0 or not media.image_urls:
            return []
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded: list[Path] = []
        for idx, url in enumerate(media.image_urls[:limit], start=1):
            ext = _guess_image_ext(url, "")
            dst = target_dir / f"note_{media.aweme_id}_{idx:02d}{ext}"
            try:
                path = await self._stream_download_file(
                    url,
                    dst,
                    max_bytes=max_bytes_per_image,
                    referer="https://www.douyin.com/",
                    min_bytes=256,
                )
                downloaded.append(path)
            except (MediaDownloadError, httpx.HTTPError) as exc:
                logger.warning(
                    "Skipping failed note image %d/%d for %s: %s",
                    idx,
                    min(limit, len(media.image_urls)),
                    media.aweme_id,
                    exc,
                )
                continue
        return downloaded

    async def health_check(self) -> HealthStatus:
        """Probe unauthenticated Douyin hot-search reachability and latency."""
        started = time.perf_counter()
        try:
            topics = await self.fetch_hot_search(limit=5)
            latency_ms = (time.perf_counter() - started) * 1000.0
            if topics:
                return HealthStatus(
                    ok=True,
                    component="http_fast",
                    message=f"OK ({len(topics)} hot topics reachable)",
                    latency_ms=round(latency_ms, 1),
                    details={"sample_topic": topics[0].word},
                )
            return HealthStatus(
                ok=False,
                component="http_fast",
                message="Hot search returned 0 topics",
                latency_ms=round(latency_ms, 1),
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return HealthStatus(
                ok=False,
                component="http_fast",
                message=str(exc),
                latency_ms=round(latency_ms, 1),
            )
