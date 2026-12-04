"""Douyin URL, share-copy, and QQ Mini-Program JSON/Share card extraction."""

from __future__ import annotations

import html
import json
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import parse_qs, urlparse

from .models import DouyinRef, MediaHint

# Douyin snowflake aweme_ids are numeric (typically 18-19 digits; accept 15-22 safely).
_AWEME_ID_RE = re.compile(r"^[0-9]{15,22}$")

# Matches http(s) URLs targeting known Douyin domains.
_DOUYIN_URL_RE = re.compile(
    r"https?://(?:[a-zA-Z0-9-]+\.)?(?:douyin\.com|iesdouyin\.com)/[^\s<>\"'`\u3000\u3002\uff0c\uff01\uff1f\uff1b\uff1a\u3010\u3011\uff08\uff09\u300a\u300b\u201c\u201d\u2018\u2019]+",
    re.IGNORECASE,
)

# Direct path patterns carrying a canonical aweme_id.
_PATH_ID_PATTERNS: tuple[tuple[re.Pattern[str], MediaHint], ...] = (
    (re.compile(r"/(?:share/)?video/([0-9]{15,22})(?:/|$)"), "video"),
    (re.compile(r"/(?:share/)?note/([0-9]{15,22})(?:/|$)"), "note"),
    (re.compile(r"/(?:share/)?slides/([0-9]{15,22})(?:/|$)"), "note"),
)

# Short-link hosts that require HTTP redirect resolution.
_SHORT_HOSTS: frozenset[str] = frozenset(("v.douyin.com", "jx.douyin.com"))

# Allowed Douyin host suffixes.
_DOUYIN_HOST_SUFFIXES: tuple[str, ...] = ("douyin.com", "iesdouyin.com")

# Query parameter names that carry aweme_id in Douyin web/share URLs.
_ID_QUERY_KEYS: tuple[str, ...] = ("modal_id", "vid", "aweme_id", "item_ids")

# Trailing ASCII punctuation often attached to URLs in chat messages.
_TRAILING_PUNCT = ".,;:!?)]}>\"'"

# Keys inside QQ JSON/Mini-Program cards most likely to carry URLs or titles.
_CARD_URL_KEYS: frozenset[str] = frozenset(
    (
        "qqdocurl",
        "jumpurl",
        "jump_url",
        "url",
        "targeturl",
        "target_url",
        "preview",
        "desc",
        "title",
        "prompt",
        "content",
        "shareurl",
        "share_url",
    )
)
_CARD_TITLE_KEYS: tuple[str, ...] = ("title", "desc", "prompt")

# Inline CQ-code JSON card fallback pattern: [CQ:json,data=...]
_CQ_JSON_RE = re.compile(r"\[CQ:json,[^\]]*data=([^\]]+)\]", re.IGNORECASE)


def is_valid_aweme_id(aweme_id: str | None) -> bool:
    """Strictly validate a numeric Douyin aweme_id (ASCII digits, 15-22 chars)."""
    if not isinstance(aweme_id, str):
        return False
    return bool(_AWEME_ID_RE.fullmatch(aweme_id.strip()))


def _clean_matched_url(raw_url: str) -> str:
    cleaned = html.unescape(raw_url.strip()).replace("\\/", "/")
    while cleaned and cleaned[-1] in _TRAILING_PUNCT:
        cleaned = cleaned[:-1]
    return cleaned


def _is_douyin_host(host: str) -> bool:
    host_l = host.lower().split(":", 1)[0]
    return any(
        host_l == suffix or host_l.endswith("." + suffix)
        for suffix in _DOUYIN_HOST_SUFFIXES
    )


def parse_douyin_url(
    url: str,
    *,
    source: str = "text",
    title_hint: str = "",
) -> DouyinRef | None:
    """Parse a single URL into a DouyinRef, or return None if not a supported Douyin link."""
    cleaned = _clean_matched_url(url)
    if not cleaned:
        return None
    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if not host or not _is_douyin_host(host):
        return None

    path = parsed.path or ""
    query = parse_qs(parsed.query)

    # 1. Explicit path match: /video/<id>, /note/<id>, /slides/<id>, /share/...
    for pattern, hint in _PATH_ID_PATTERNS:
        m = pattern.search(path)
        if m and is_valid_aweme_id(m.group(1)):
            return DouyinRef(
                raw_url=cleaned,
                aweme_id=m.group(1),
                media_hint=hint,
                source=source,
                title_hint=title_hint.strip(),
            )

    # 2. Query parameter match: modal_id=<id>, vid=<id>, aweme_id=<id>, etc.
    for key in _ID_QUERY_KEYS:
        values = query.get(key)
        if not values:
            continue
        for candidate in values:
            candidate_str = candidate.strip()
            if is_valid_aweme_id(candidate_str):
                hint: MediaHint = "note" if "/note" in path or "/slides" in path else "video"
                return DouyinRef(
                    raw_url=cleaned,
                    aweme_id=candidate_str,
                    media_hint=hint,
                    source=source,
                    title_hint=title_hint.strip(),
                )

    # 3. Short link domains (v.douyin.com/xxx, jx.douyin.com/xxx)
    if host in _SHORT_HOSTS and len(path.strip("/")) >= 3:
        return DouyinRef(
            raw_url=cleaned,
            aweme_id=None,
            media_hint="unknown",
            source=source,
            title_hint=title_hint.strip(),
        )

    # 4. jingxuan.douyin.com or mobile share links carrying a short slug / opaque redirect
    if host == "jingxuan.douyin.com" and len(path.strip("/")) >= 3:
        return DouyinRef(
            raw_url=cleaned,
            aweme_id=None,
            media_hint="unknown",
            source=source,
            title_hint=title_hint.strip(),
        )

    return None


def _dedupe_refs(refs: list[DouyinRef]) -> list[DouyinRef]:
    seen: dict[str, DouyinRef] = {}
    ordered: list[DouyinRef] = []
    for ref in refs:
        key = ref.canonical_key
        existing = seen.get(key)
        if existing is None:
            seen[key] = ref
            ordered.append(ref)
        else:
            # Prefer richer metadata if a duplicate carries a title hint or specific media hint.
            if not existing.title_hint and ref.title_hint:
                existing.title_hint = ref.title_hint
            if existing.media_hint == "unknown" and ref.media_hint != "unknown":
                existing.media_hint = ref.media_hint
    return ordered


def extract_douyin_refs_from_text(
    text: str,
    *,
    source: str = "text",
    title_hint: str = "",
) -> list[DouyinRef]:
    """Extract all valid Douyin references from plain text, share copy, or CQ-json strings."""
    if not text or not isinstance(text, str):
        return []

    refs: list[DouyinRef] = []

    # Check for inline CQ:json payloads first so escaped cards inside text also parse cleanly.
    for cq_match in _CQ_JSON_RE.finditer(text):
        raw_cq = (
            cq_match.group(1)
            .replace("&#44;", ",")
            .replace("&#91;", "[")
            .replace("&#93;", "]")
        )
        raw_cq = html.unescape(raw_cq)
        refs.extend(extract_douyin_refs_from_json_card(raw_cq))

    normalized = html.unescape(text).replace("\\/", "/")
    for match in _DOUYIN_URL_RE.finditer(normalized):
        parsed = parse_douyin_url(match.group(0), source=source, title_hint=title_hint)
        if parsed is not None:
            refs.append(parsed)

    return _dedupe_refs(refs)


def _decode_json_value(value: Any, *, max_depth: int = 3) -> Any:
    """Safely decode JSON strings (including nested double-encoded JSON cards)."""
    current = value
    for _ in range(max_depth):
        if isinstance(current, str):
            stripped = html.unescape(current).strip()
            if (stripped.startswith("{") and stripped.endswith("}")) or (
                stripped.startswith("[") and stripped.endswith("]")
            ):
                try:
                    current = json.loads(stripped)
                    continue
                except json.JSONDecodeError:
                    break
        break
    return current


def _collect_card_title(obj: Mapping[str, Any]) -> str:
    for key in _CARD_TITLE_KEYS:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            cleaned = val.strip()
            if not cleaned.startswith("http"):
                return cleaned[:160]
    return ""


def _walk_json_card(
    node: Any,
    refs: list[DouyinRef],
    *,
    inherited_title: str = "",
    depth: int = 0,
) -> None:
    if depth > 12 or node is None:
        return
    if isinstance(node, str):
        decoded = _decode_json_value(node, max_depth=2)
        if decoded is not node:
            _walk_json_card(decoded, refs, inherited_title=inherited_title, depth=depth + 1)
            return
        refs.extend(
            extract_douyin_refs_from_text(
                node, source="qq_json", title_hint=inherited_title
            )
        )
        return
    if isinstance(node, Mapping):
        local_title = _collect_card_title(node) or inherited_title
        # Inspect prioritized URL/text keys first so title_hint stays closely bound.
        for key, val in node.items():
            key_l = str(key).lower()
            if isinstance(val, str):
                if key_l in _CARD_URL_KEYS or "douyin" in val.lower() or val.strip().startswith("{"):
                    _walk_json_card(val, refs, inherited_title=local_title, depth=depth + 1)
            elif isinstance(val, (Mapping, list, tuple)):
                _walk_json_card(val, refs, inherited_title=local_title, depth=depth + 1)
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            _walk_json_card(item, refs, inherited_title=inherited_title, depth=depth + 1)


def extract_douyin_refs_from_json_card(
    raw_data: str | Mapping[str, Any] | Any,
) -> list[DouyinRef]:
    """Extract Douyin references from a QQ Mini-Program / Share JSON card payload."""
    if raw_data is None:
        return []
    decoded = _decode_json_value(raw_data, max_depth=3)
    refs: list[DouyinRef] = []
    _walk_json_card(decoded, refs)
    return _dedupe_refs(refs)


def _extract_from_segment(seg: Any, refs: list[DouyinRef], *, depth: int = 0) -> None:
    if seg is None or depth > 4:
        return

    if isinstance(seg, str):
        refs.extend(extract_douyin_refs_from_text(seg, source="text"))
        return

    if isinstance(seg, Mapping):
        seg_type = str(seg.get("type", "")).lower()
        data = seg.get("data", seg)
        if seg_type == "json":
            refs.extend(extract_douyin_refs_from_json_card(data))
            return
        if seg_type == "share":
            if isinstance(data, Mapping):
                title = _collect_card_title(data)
                for key in ("url", "qqdocurl", "jumpUrl", "targetUrl", "content"):
                    val = data.get(key)
                    if isinstance(val, str):
                        refs.extend(
                            extract_douyin_refs_from_text(
                                val, source="share_card", title_hint=title
                            )
                        )
            return
        for key in ("text", "url", "data", "content"):
            val = seg.get(key)
            if isinstance(val, str):
                refs.extend(extract_douyin_refs_from_text(val, source="text"))
        return

    cls_name = type(seg).__name__.lower()
    seg_type_attr = str(getattr(seg, "type", "") or "").lower()

    if cls_name == "json" or seg_type_attr == "json":
        payload = getattr(seg, "data", None)
        refs.extend(extract_douyin_refs_from_json_card(payload))
        return

    if cls_name == "share" or seg_type_attr == "share":
        title = str(getattr(seg, "title", "") or getattr(seg, "content", "") or "").strip()
        for attr in ("url", "content", "data"):
            val = getattr(seg, attr, None)
            if isinstance(val, str):
                refs.extend(
                    extract_douyin_refs_from_text(
                        val, source="share_card", title_hint=title
                    )
                )
            elif isinstance(val, Mapping):
                refs.extend(extract_douyin_refs_from_json_card(val))
        return

    if cls_name == "reply" or seg_type_attr == "reply":
        for attr in ("message_str", "text"):
            val = getattr(seg, attr, None)
            if isinstance(val, str):
                refs.extend(extract_douyin_refs_from_text(val, source="reply"))
        chain = getattr(seg, "chain", None) or getattr(seg, "message", None)
        if isinstance(chain, (list, tuple)):
            for child in chain:
                _extract_from_segment(child, refs, depth=depth + 1)
        return

    # Generic fallback for Plain / Text / custom components.
    for attr in ("text", "url", "data"):
        val = getattr(seg, attr, None)
        if isinstance(val, str) and val:
            if val.strip().startswith("{"):
                refs.extend(extract_douyin_refs_from_json_card(val))
            else:
                refs.extend(extract_douyin_refs_from_text(val, source="text"))
        elif isinstance(val, Mapping):
            refs.extend(extract_douyin_refs_from_json_card(val))


def extract_douyin_refs_from_event(event: Any) -> list[DouyinRef]:
    """Safely duck-type an AstrBot AstrMessageEvent to extract all Douyin refs."""
    if event is None:
        return []

    refs: list[DouyinRef] = []

    message_str = getattr(event, "message_str", None)
    if isinstance(message_str, str) and message_str:
        refs.extend(extract_douyin_refs_from_text(message_str, source="text"))

    message_obj = getattr(event, "message_obj", None)
    if message_obj is not None:
        raw_message = getattr(message_obj, "message", None)
        if isinstance(raw_message, (list, tuple)):
            for seg in raw_message:
                _extract_from_segment(seg, refs)
        elif isinstance(raw_message, str):
            refs.extend(extract_douyin_refs_from_text(raw_message, source="text"))

        raw_str = getattr(message_obj, "message_str", None)
        if isinstance(raw_str, str) and raw_str and raw_str != message_str:
            refs.extend(extract_douyin_refs_from_text(raw_str, source="text"))

    # Also support direct get_messages() if event provides it without message_obj.message
    get_messages = getattr(event, "get_messages", None)
    if callable(get_messages):
        try:
            segs = get_messages()
        except Exception:
            segs = None
        if isinstance(segs, (list, tuple)):
            for seg in segs:
                _extract_from_segment(seg, refs)

    return _dedupe_refs(refs)


class UrlDebounceCache:
    """Short-TTL in-memory debounce cache to prevent duplicate handling of burst shares."""

    def __init__(
        self,
        ttl_seconds: float = 15.0,
        *,
        max_size: int = 512,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_size = max(16, int(max_size))
        self._clock = clock or time.monotonic
        self._entries: OrderedDict[str, float] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        if self.ttl_seconds <= 0:
            self._entries.clear()
            return
        expired = [k for k, exp in self._entries.items() if exp <= now]
        for k in expired:
            self._entries.pop(k, None)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)

    @staticmethod
    def _make_key(key: str, scope: str) -> str:
        return f"{scope}::{key}" if scope else key

    def is_recent(self, key: str, *, scope: str = "") -> bool:
        now = self._clock()
        self._evict_expired(now)
        full_key = self._make_key(key, scope)
        exp = self._entries.get(full_key)
        return exp is not None and exp > now

    def check_and_mark(self, key: str, *, scope: str = "") -> bool:
        """Return True if key was already seen within TTL; otherwise mark it and return False."""
        if self.ttl_seconds <= 0:
            return False
        now = self._clock()
        self._evict_expired(now)
        full_key = self._make_key(key, scope)
        exp = self._entries.get(full_key)
        if exp is not None and exp > now:
            self._entries.move_to_end(full_key)
            return True
        self._entries[full_key] = now + self.ttl_seconds
        self._entries.move_to_end(full_key)
        while len(self._entries) > self.max_size:
            self._entries.popitem(last=False)
        return False

    def clear(self) -> None:
        self._entries.clear()
