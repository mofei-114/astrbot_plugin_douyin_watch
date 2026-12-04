"""Pure-Python protobuf wire codec & message parser for Douyin imapi get_by_conversation."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from ..models import DmMessage, DmQuotedRef, MediaHint
from ..url_parser import is_valid_aweme_id

IMAPI_GET_BY_CONVERSATION_URL = (
    "https://imapi.douyin.com/v1/message/get_by_conversation"
)

_ENCRYPTED_IMAGE_AWE_TYPES: frozenset[int] = frozenset((2702, 2703, 2704))
_STICKER_AWE_TYPES: frozenset[int] = frozenset((500, 501, 507, 508, 510, 514, 516))
_VIDEO_CARD_AWE_TYPES: frozenset[int] = frozenset(
    (800, 801, 803, 11054, 11055, 11063, 11066, 11067, 11069, 11070)
)
_COMMENT_CARD_AWE_TYPES: frozenset[int] = frozenset((10500, 11029, 10401))
_PLAIN_TEXT_AWE_TYPES: frozenset[int] = frozenset((0, 700, 701, 703))


# ------------------------------------------------------------------
# Pure-Python Protobuf Wire Primitives
# ------------------------------------------------------------------


def encode_varint(value: int) -> bytes:
    """Encode a non-negative (or 64-bit two's complement) integer as protobuf varint."""
    n = int(value)
    if n < 0:
        n &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def encode_field_varint(field_num: int, value: int) -> bytes:
    tag = (int(field_num) << 3) | 0
    return encode_varint(tag) + encode_varint(value)


def encode_field_bytes(field_num: int, data: bytes) -> bytes:
    tag = (int(field_num) << 3) | 2
    return encode_varint(tag) + encode_varint(len(data)) + data


def encode_field_string(field_num: int, text: str) -> bytes:
    return encode_field_bytes(field_num, (text or "").encode("utf-8"))


def decode_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    """Decode a protobuf varint starting at `pos`. Returns `(value, next_pos)`."""
    result = 0
    shift = 0
    length = len(buf)
    while pos < length and shift <= 70:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
    raise ValueError("Truncated or invalid protobuf varint")


def parse_proto_fields(buf: bytes | bytearray | memoryview) -> dict[int, list[tuple[int, Any]]]:
    """Parse raw protobuf wire bytes into `{field_num: [(wire_type, value), ...]}`."""
    view = memoryview(buf)
    pos = 0
    end = len(view)
    fields: dict[int, list[tuple[int, Any]]] = {}
    while pos < end:
        tag, pos = decode_varint(view, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num <= 0:
            raise ValueError(f"Invalid protobuf field number: {field_num}")
        if wire_type == 0:
            val, pos = decode_varint(view, pos)
        elif wire_type == 1:
            if pos + 8 > end:
                raise ValueError("Truncated protobuf fixed64 field")
            val = bytes(view[pos : pos + 8])
            pos += 8
        elif wire_type == 2:
            seg_len, pos = decode_varint(view, pos)
            if seg_len < 0 or pos + seg_len > end:
                raise ValueError("Truncated protobuf length-delimited field")
            val = bytes(view[pos : pos + seg_len])
            pos += seg_len
        elif wire_type == 5:
            if pos + 4 > end:
                raise ValueError("Truncated protobuf fixed32 field")
            val = bytes(view[pos : pos + 4])
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")
        fields.setdefault(field_num, []).append((wire_type, val))
    return fields


def _first_bytes(fields: Mapping[int, list[tuple[int, Any]]], field_num: int) -> bytes | None:
    for wire_type, val in fields.get(field_num, ()):
        if wire_type == 2 and isinstance(val, (bytes, bytearray)):
            return bytes(val)
    return None


def _all_bytes(fields: Mapping[int, list[tuple[int, Any]]], field_num: int) -> list[bytes]:
    return [
        bytes(val)
        for wire_type, val in fields.get(field_num, ())
        if wire_type == 2 and isinstance(val, (bytes, bytearray))
    ]


def _first_str(fields: Mapping[int, list[tuple[int, Any]]], field_num: int) -> str:
    raw = _first_bytes(fields, field_num)
    if raw is None:
        return ""
    return raw.decode("utf-8", errors="replace")


def _first_varint(
    fields: Mapping[int, list[tuple[int, Any]]],
    field_num: int,
    default: int = 0,
) -> int:
    for wire_type, val in fields.get(field_num, ()):
        if wire_type == 0 and isinstance(val, int):
            return val
    return default


# ------------------------------------------------------------------
# imapi get_by_conversation Request / Response Codecs (#43 §1)
# ------------------------------------------------------------------


def parse_conv_request_body(buf: bytes) -> tuple[str, int] | None:
    """Extract `(real_conv_id, short_id)` from captured `get_by_conversation` POST bytes.

    Wire path: outer `f8` (bytes) -> inner `f301` (bytes) -> `f1` (str), `f3` (varint).
    """
    if not buf:
        return None
    try:
        outer = parse_proto_fields(buf)
        f8 = _first_bytes(outer, 8)
        if not f8:
            return None
        body = parse_proto_fields(f8)
        f301 = _first_bytes(body, 301)
        if not f301:
            return None
        query = parse_proto_fields(f301)
    except ValueError:
        return None

    real_conv_id = _first_str(query, 1).strip()
    short_id = _first_varint(query, 3, 0)
    if not real_conv_id or short_id <= 0:
        return None
    return real_conv_id, short_id


def build_get_by_conversation_request(
    real_conv_id: str,
    short_id: int,
    *,
    cursor_ts: int = 9_999_999_999_999_999,
    conv_type: int = 1,
    limit: int = 50,
    seq_id: int = 10027,
) -> bytes:
    """Build exact protobuf POST payload for `imapi.douyin.com/v1/message/get_by_conversation`."""
    inner = b"".join(
        (
            encode_field_string(1, real_conv_id),
            encode_field_varint(2, conv_type),
            encode_field_varint(3, int(short_id)),
            encode_field_varint(4, 1),
            encode_field_varint(5, int(cursor_ts)),
            encode_field_varint(6, max(1, int(limit))),
        )
    )
    wrapped_body = encode_field_bytes(301, inner)
    return b"".join(
        (
            encode_field_varint(1, 301),
            encode_field_varint(2, int(seq_id)),
            encode_field_string(3, "0.1.6"),
            encode_field_string(4, ""),
            encode_field_varint(5, 3),
            encode_field_varint(6, 0),
            encode_field_string(7, "fef1a80:p/lzg/store"),
            encode_field_bytes(8, wrapped_body),
            encode_field_string(9, "0"),
            encode_field_string(11, "douyin_pc"),
            encode_field_string(14, "360000"),
            encode_field_varint(18, 1),
            encode_field_string(21, "douyin_pc"),
        )
    )


def _decode_ref_msg(raw: bytes | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        ref_fields = parse_proto_fields(raw)
    except ValueError:
        return None
    quoted_id = _first_varint(ref_fields, 1, 0)
    meta_str = _first_str(ref_fields, 2).strip()
    meta_obj: dict[str, Any] = {}
    if meta_str:
        try:
            decoded = json.loads(meta_str)
            if isinstance(decoded, Mapping):
                meta_obj = dict(decoded)
        except json.JSONDecodeError:
            meta_obj = {"content": meta_str}
    if not quoted_id and not meta_obj:
        return None
    return {
        "server_id": quoted_id,
        "meta": meta_obj,
    }


def _decode_message_body(raw: bytes) -> dict[str, Any] | None:
    try:
        fields = parse_proto_fields(raw)
    except ValueError:
        return None
    server_id = _first_varint(fields, 3, 0)
    if server_id <= 0:
        return None
    return {
        "conv_id": _first_str(fields, 1).strip(),
        "server_id": server_id,
        "created_at_us": _first_varint(fields, 4, 0),
        "type_code": _first_varint(fields, 6, 0),
        "sender_uid": str(_first_varint(fields, 7, 0) or ""),
        "content_json": _first_str(fields, 8),
        "is_recalled": _first_varint(fields, 11, 0),
        "sender_sec_uid": _first_str(fields, 14).strip(),
        "ref_msg": _decode_ref_msg(_first_bytes(fields, 18)),
    }


def decode_get_by_conversation_response(
    buf: bytes,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Decode `get_by_conversation` protobuf response into `(raw_messages, next_ts, has_more)`."""
    if not buf:
        return [], 0, False
    outer = parse_proto_fields(buf)
    f6 = _first_bytes(outer, 6)
    if not f6:
        return [], 0, False
    body = parse_proto_fields(f6)
    f301 = _first_bytes(body, 301)
    if not f301:
        return [], 0, False
    inner = parse_proto_fields(f301)

    messages: list[dict[str, Any]] = []
    for msg_bytes in _all_bytes(inner, 1):
        decoded = _decode_message_body(msg_bytes)
        if decoded is not None:
            messages.append(decoded)
    next_ts = _first_varint(inner, 2, 0)
    has_more = bool(_first_varint(inner, 3, 0))
    return messages, next_ts, has_more


# ------------------------------------------------------------------
# Message Content Classification & AES-256-GCM Image Decryption
# ------------------------------------------------------------------


def _normalize_timestamp_ms(raw_ts: int) -> int:
    ts = int(raw_ts or 0)
    if ts <= 0:
        return 0
    if ts >= 10**14:
        return ts // 1000
    if ts < 10**11:
        return ts * 1000
    return ts


def _extract_direct_url_list(container: Mapping[str, Any], *keys: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for key in keys:
        val = container.get(key)
        if isinstance(val, list):
            for entry in val:
                if isinstance(entry, str) and entry.strip().startswith(("http://", "https://")):
                    u = entry.strip()
                    if u not in seen:
                        seen.add(u)
                        urls.append(u)
        elif isinstance(val, Mapping) and isinstance(val.get("url_list"), list):
            for entry in val["url_list"]:
                if isinstance(entry, str) and entry.strip().startswith(("http://", "https://")):
                    u = entry.strip()
                    if u not in seen:
                        seen.add(u)
                        urls.append(u)
    return urls


def _resolve_nickname(
    sender_sec_uid: str,
    sender_uid: str,
    nickname_lookup: Mapping[str, str] | Callable[[str], str] | None,
) -> str:
    if nickname_lookup is None:
        return ""
    if callable(nickname_lookup):
        for key in (sender_sec_uid, sender_uid):
            if key:
                try:
                    found = str(nickname_lookup(key) or "").strip()
                    if found:
                        return found
                except Exception:
                    continue
        return ""
    for key in (sender_sec_uid, sender_uid):
        if key and key in nickname_lookup:
            found = str(nickname_lookup[key] or "").strip()
            if found:
                return found
    return ""


def _parse_quoted_ref(ref_msg: Any) -> DmQuotedRef | None:
    if not isinstance(ref_msg, Mapping):
        return None
    server_id = int(ref_msg.get("server_id") or 0)
    meta = ref_msg.get("meta") if isinstance(ref_msg.get("meta"), Mapping) else {}
    quoted_text = str(
        meta.get("refmsg_content") or meta.get("content") or ""
    ).strip()
    if quoted_text.startswith("{") and quoted_text.endswith("}"):
        try:
            inner = json.loads(quoted_text)
            if isinstance(inner, Mapping):
                quoted_text = str(
                    inner.get("text")
                    or inner.get("content_title")
                    or inner.get("aweme_title")
                    or quoted_text
                ).strip()
        except json.JSONDecodeError:
            pass
    nickname = str(meta.get("nickname") or "").strip()
    sec_uid = str(meta.get("refmsg_sec_uid") or "").strip()
    if not server_id and not quoted_text:
        return None
    return DmQuotedRef(
        server_id=server_id,
        text=quoted_text,
        nickname=nickname,
        sec_uid=sec_uid,
    )


def parse_dm_message(
    raw_msg: Mapping[str, Any],
    *,
    expected_conv_id: str = "",
    self_uid: str = "",
    nickname_lookup: Mapping[str, str] | Callable[[str], str] | None = None,
    include_self: bool = False,
) -> DmMessage | None:
    """Parse a decoded `MessageBody` dict into a structured `DmMessage`.

    Applies `#43` §1 exact parsing priority:
    1. Recalled skip + `conv_id` verification + self-UID filtering.
    2. Voice -> Encrypted Image -> Sticker -> Shared Video Card -> Shared Note Card
       -> Comment Share Card -> Self-Shot DM Video -> Plain Text.
    """
    if int(raw_msg.get("is_recalled") or 0) != 0:
        return None

    conv_id = str(raw_msg.get("conv_id") or "").strip()
    if expected_conv_id and conv_id and conv_id != expected_conv_id:
        return None

    sender_uid = str(raw_msg.get("sender_uid") or "").strip()
    if not include_self and self_uid and sender_uid == str(self_uid).strip():
        return None

    server_id = int(raw_msg.get("server_id") or 0)
    if server_id <= 0:
        return None

    type_code = int(raw_msg.get("type_code") or 0)
    created_at_ms = _normalize_timestamp_ms(int(raw_msg.get("created_at_us") or 0))
    sender_sec_uid = str(raw_msg.get("sender_sec_uid") or "").strip()
    sender_nickname = _resolve_nickname(sender_sec_uid, sender_uid, nickname_lookup)
    quoted = _parse_quoted_ref(raw_msg.get("ref_msg"))

    raw_content_str = str(raw_msg.get("content_json") or "").strip()
    cj: dict[str, Any] = {}
    if raw_content_str:
        try:
            decoded_cj = json.loads(raw_content_str)
            if isinstance(decoded_cj, Mapping):
                cj = dict(decoded_cj)
        except json.JSONDecodeError:
            cj = {"text": raw_content_str}

    try:
        awe_type = int(cj.get("aweType") or 0)
    except (TypeError, ValueError):
        awe_type = 0
    try:
        aweme_type = int(cj.get("awemeType") or 0)
    except (TypeError, ValueError):
        aweme_type = 0

    msg = DmMessage(
        server_id=server_id,
        conv_id=conv_id or expected_conv_id,
        sender_uid=sender_uid,
        sender_nickname=sender_nickname,
        sender_sec_uid=sender_sec_uid,
        created_at_ms=created_at_ms,
        type_code=type_code,
        awe_type=awe_type,
        quoted=quoted,
        raw_content_json=cj,
    )

    # 1. Voice (MUST check BEFORE generic text because aweType == 0!)
    ru = cj.get("resource_url")
    if (
        awe_type == 0
        and isinstance(ru, Mapping)
        and isinstance(ru.get("url_list"), list)
        and ru["url_list"]
        and (cj.get("duration") is not None or ru.get("duration") is not None)
    ):
        voice_urls = _extract_direct_url_list(ru, "url_list")
        if voice_urls:
            msg.voice_url = voice_urls[0]
            try:
                msg.voice_duration_ms = int(cj.get("duration") or ru.get("duration") or 0)
            except (TypeError, ValueError):
                msg.voice_duration_ms = 0
            msg.text = "[语音消息]"
            return msg

    # 2. Encrypted Image (aweType 2702 / 2703 / 2704)
    if awe_type in _ENCRYPTED_IMAGE_AWE_TYPES and isinstance(ru, Mapping):
        skey = str(ru.get("skey") or "").strip()
        urls = _extract_direct_url_list(
            ru, "origin_url_list", "large_url_list", "medium_url_list"
        )
        if urls and skey:
            msg.encrypted_image_specs.append({"urls": urls, "skey": skey})
            msg.text = "[图片]"
            return msg

    # 3. Sticker / Animated Emoji
    if awe_type in _STICKER_AWE_TYPES:
        display_name = str(cj.get("display_name") or cj.get("text") or "").strip()
        msg.text = f"[表情:{display_name}]" if display_name else "[表情]"
        return msg

    # 4 & 5. Shared Video Card (type_code==8 / video aweTypes) & Shared Note Card (type_code==77 / awemeType==68)
    raw_item_id = str(cj.get("itemId") or cj.get("aweme_id") or "").strip()
    is_note_card = type_code == 77 or aweme_type == 68
    is_video_card = type_code == 8 or awe_type in _VIDEO_CARD_AWE_TYPES

    if (is_note_card or is_video_card) and is_valid_aweme_id(raw_item_id):
        hint: MediaHint = "note" if is_note_card else "video"
        msg.shared_aweme_id = raw_item_id
        msg.shared_media_hint = hint
        msg.shared_title = str(
            cj.get("content_title")
            or cj.get("aweme_title")
            or cj.get("title")
            or cj.get("push_detail")
            or ""
        ).strip()
        msg.shared_author = str(
            cj.get("content_name") or cj.get("author_name") or ""
        ).strip()
        label = "分享了抖音图文" if hint == "note" else "分享了抖音视频"
        extra = f"《{msg.shared_title}》" if msg.shared_title else ""
        msg.text = f"[{label}{extra}] {msg.shared_canonical_url}".strip()
        return msg

    # 6. Comment Share Card (aweType 10500 / 11029 / 10401)
    if awe_type in _COMMENT_CARD_AWE_TYPES:
        comment_text = str(cj.get("comment") or cj.get("text") or "").strip()
        aweme_title = str(cj.get("aweme_title") or cj.get("content_title") or "").strip()
        if is_valid_aweme_id(raw_item_id):
            msg.shared_aweme_id = raw_item_id
            msg.shared_media_hint = "note" if aweme_type == 68 else "video"
            msg.shared_title = aweme_title
        parts = ["[分享了一条评论]"]
        if aweme_title:
            parts.append(f"视频：{aweme_title}")
        if comment_text:
            parts.append(f"评论：{comment_text}")
        if msg.shared_canonical_url:
            parts.append(msg.shared_canonical_url)
        msg.text = " ".join(parts)
        return msg

    # 7. Self-Shot DM Video (encrypted CENC video + AES-GCM poster cover)
    video_node = cj.get("video")
    poster_node = cj.get("poster")
    if isinstance(video_node, Mapping) and video_node.get("vid"):
        if isinstance(poster_node, Mapping):
            skey = str(poster_node.get("skey") or "").strip()
            urls = _extract_direct_url_list(
                poster_node, "origin_url_list", "large_url_list", "medium_url_list"
            )
            if urls and skey:
                msg.encrypted_image_specs.append({"urls": urls, "skey": skey})
        msg.text = "[私信视频]"
        return msg

    # 8. Plain Text (type_code == 7 or generic text fallback)
    if type_code == 7 or awe_type in _PLAIN_TEXT_AWE_TYPES or cj:
        text = str(
            cj.get("text") or cj.get("content") or cj.get("description") or ""
        ).strip()
        msg.text = text
        return msg

    return msg


def sniff_image_ext(data: bytes) -> str:
    """Detect image/media file extension from magic header bytes."""
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12].lower()
        if brand in (b"heic", b"heix", b"mif1", b"msf1"):
            return ".heic"
        return ".mp4"
    return ".bin"


def decrypt_dm_image_bytes(ciphertext: bytes, skey_hex: str) -> tuple[bytes, str]:
    """Decrypt Douyin DM AES-256-GCM encrypted image bytes (`nonce=data[:12]`).

    Returns:
        `(plaintext_bytes, sniffed_ext)`
    """
    if not ciphertext or len(ciphertext) <= 12:
        raise ValueError("Encrypted DM image payload too short (<= 12 bytes)")
    try:
        key = bytes.fromhex((skey_hex or "").strip())
    except ValueError as exc:
        raise ValueError("Invalid hex skey for DM image decryption") from exc
    if len(key) != 32:
        raise ValueError(f"Expected 32-byte AES-256 key, got {len(key)} bytes")

    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "cryptography package is required to decrypt Douyin DM AES-256-GCM images"
        ) from exc

    plaintext = AESGCM(key).decrypt(ciphertext[:12], ciphertext[12:], None)
    return plaintext, sniff_image_ext(plaintext)
