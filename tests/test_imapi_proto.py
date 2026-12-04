"""Unit tests for douyin_watch.dm.imapi_proto (protobuf codec, message types, AES-256-GCM)."""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from douyin_watch.dm.imapi_proto import (
    build_get_by_conversation_request,
    decode_get_by_conversation_response,
    decrypt_dm_image_bytes,
    encode_field_bytes,
    encode_field_string,
    encode_field_varint,
    parse_conv_request_body,
    parse_dm_message,
    parse_proto_fields,
    sniff_image_ext,
)


def _encode_message_body(
    *,
    conv_id: str,
    server_id: int,
    created_at_us: int,
    type_code: int,
    sender_uid: int,
    content_obj: dict[str, Any],
    is_recalled: int = 0,
    sender_sec_uid: str = "sec_peer_1",
    ref_msg: bytes | None = None,
) -> bytes:
    parts = [
        encode_field_string(1, conv_id),
        encode_field_varint(3, server_id),
        encode_field_varint(4, created_at_us),
        encode_field_varint(6, type_code),
        encode_field_varint(7, sender_uid),
        encode_field_string(8, json.dumps(content_obj, ensure_ascii=False)),
        encode_field_varint(11, is_recalled),
        encode_field_string(14, sender_sec_uid),
    ]
    if ref_msg is not None:
        parts.append(encode_field_bytes(18, ref_msg))
    return b"".join(parts)


def _encode_imapi_response(
    msg_bodies: list[bytes],
    *,
    next_ts: int = 123456789,
    has_more: bool = True,
) -> bytes:
    inner = b"".join(
        [encode_field_bytes(1, mb) for mb in msg_bodies]
        + [
            encode_field_varint(2, next_ts),
            encode_field_varint(3, 1 if has_more else 0),
        ]
    )
    return encode_field_bytes(6, encode_field_bytes(301, inner))


def test_request_protobuf_roundtrip_and_wire_fields() -> None:
    req = build_get_by_conversation_request(
        "0:1:111111:222222",
        9876543210,
        cursor_ts=9_999_999_999_999_999,
        conv_type=1,
        limit=50,
    )
    parsed = parse_conv_request_body(req)
    assert parsed == ("0:1:111111:222222", 9876543210)

    outer = parse_proto_fields(req)
    assert outer[1][0][1] == 301  # cmd
    assert outer[6][0][1] == 0  # inbox_type
    assert outer[11][0][1] == b"douyin_pc"
    assert parse_conv_request_body(b"") is None
    assert parse_conv_request_body(b"\xff\xff\xff") is None


def test_decode_response_and_parse_all_message_types() -> None:
    conv_id = "0:1:10001:20002"
    ref_bytes = encode_field_varint(1, 50001) + encode_field_string(
        2,
        json.dumps(
            {
                "nickname": "小美",
                "refmsg_sec_uid": "sec_me",
                "refmsg_content": json.dumps({"text": "早安呀"}, ensure_ascii=False),
            },
            ensure_ascii=False,
        ),
    )

    bodies = [
        # 1. Plain text with quoted reply
        _encode_message_body(
            conv_id=conv_id,
            server_id=60001,
            created_at_us=1_733_300_000_000_000,
            type_code=7,
            sender_uid=20002,
            content_obj={"aweType": 0, "text": "早上好！刚看到一个搞笑视频"},
            ref_msg=ref_bytes,
        ),
        # 2. Voice message (aweType == 0 with resource_url + duration -> checked BEFORE text!)
        _encode_message_body(
            conv_id=conv_id,
            server_id=60002,
            created_at_us=1_733_300_001_000_000,
            type_code=7,
            sender_uid=20002,
            content_obj={
                "aweType": 0,
                "text": "should_not_win",
                "duration": 4200,
                "resource_url": {"url_list": ["https://cdn.example.com/voice.m4a"]},
            },
        ),
        # 3. Encrypted image (aweType=2702, direct list origin_url_list)
        _encode_message_body(
            conv_id=conv_id,
            server_id=60003,
            created_at_us=1_733_300_002_000_000,
            type_code=27,
            sender_uid=20002,
            content_obj={
                "aweType": 2702,
                "resource_url": {
                    "skey": "aa" * 32,
                    "origin_url_list": ["https://cdn.example.com/enc_img.bin"],
                },
            },
        ),
        # 4. Sticker
        _encode_message_body(
            conv_id=conv_id,
            server_id=60004,
            created_at_us=1_733_300_003_000_000,
            type_code=5,
            sender_uid=20002,
            content_obj={"aweType": 507, "display_name": "比心"},
        ),
        # 5. Shared Video Card (type_code=8 -> itemId)
        _encode_message_body(
            conv_id=conv_id,
            server_id=60005,
            created_at_us=1_733_300_004_000_000,
            type_code=8,
            sender_uid=20002,
            content_obj={
                "aweType": 800,
                "awemeType": 0,
                "itemId": "7660875690212492466",
                "content_title": "橘猫打呼噜实拍",
                "content_name": "养猫人",
            },
        ),
        # 6. Shared Note / Photo Carousel Card (type_code=77, awemeType=68)
        _encode_message_body(
            conv_id=conv_id,
            server_id=60006,
            created_at_us=1_733_300_005_000_000,
            type_code=77,
            sender_uid=20002,
            content_obj={
                "aweType": 0,
                "awemeType": 68,
                "itemId": "7312345678901234567",
                "imageCount": 5,
                "content_title": "周末胶片街拍",
                "content_name": "胶片日记",
            },
        ),
        # 7. Comment Share Card (aweType=10500)
        _encode_message_body(
            conv_id=conv_id,
            server_id=60007,
            created_at_us=1_733_300_006_000_000,
            type_code=105,
            sender_uid=20002,
            content_obj={
                "aweType": 10500,
                "itemId": "6914948781100338440",
                "aweme_title": "暖光人像",
                "comment": "这光线绝了",
            },
        ),
        # 8. Self-shot DM video with encrypted poster
        _encode_message_body(
            conv_id=conv_id,
            server_id=60008,
            created_at_us=1_733_300_007_000_000,
            type_code=30,
            sender_uid=20002,
            content_obj={
                "video": {"vid": "v0200fg10000abc"},
                "poster": {
                    "skey": "bb" * 32,
                    "origin_url_list": ["https://cdn.example.com/poster.bin"],
                },
            },
        ),
        # 9. Recalled message (must be skipped)
        _encode_message_body(
            conv_id=conv_id,
            server_id=60009,
            created_at_us=1_733_300_008_000_000,
            type_code=7,
            sender_uid=20002,
            content_obj={"text": "撤回的消息"},
            is_recalled=1,
        ),
        # 10. Self message (must be filtered when include_self=False)
        _encode_message_body(
            conv_id=conv_id,
            server_id=60010,
            created_at_us=1_733_300_009_000_000,
            type_code=7,
            sender_uid=10001,
            content_obj={"text": "我自己发的"},
        ),
        # 11. Wrong conv_id (must be dropped)
        _encode_message_body(
            conv_id="0:1:99999:88888",
            server_id=60011,
            created_at_us=1_733_300_010_000_000,
            type_code=7,
            sender_uid=20002,
            content_obj={"text": "串台消息"},
        ),
    ]

    resp_buf = _encode_imapi_response(bodies, next_ts=555555, has_more=True)
    raw_msgs, next_ts, has_more = decode_get_by_conversation_response(resp_buf)
    assert len(raw_msgs) == 11
    assert next_ts == 555555 and has_more is True

    nicks = {"sec_peer_1": "好友小明"}
    parsed = [
        m
        for r in raw_msgs
        if (
            m := parse_dm_message(
                r, expected_conv_id=conv_id, self_uid="10001", nickname_lookup=nicks
            )
        )
        is not None
    ]
    assert [m.server_id for m in parsed] == [
        60001,
        60002,
        60003,
        60004,
        60005,
        60006,
        60007,
        60008,
    ]

    # 1. Text + quoted
    assert parsed[0].text == "早上好！刚看到一个搞笑视频"
    assert parsed[0].sender_nickname == "好友小明"
    assert parsed[0].quoted is not None
    assert parsed[0].quoted.server_id == 50001 and parsed[0].quoted.text == "早安呀"

    # 2. Voice
    assert parsed[1].voice_url == "https://cdn.example.com/voice.m4a"
    assert parsed[1].voice_duration_ms == 4200

    # 3. Encrypted image
    assert len(parsed[2].encrypted_image_specs) == 1
    assert parsed[2].encrypted_image_specs[0]["urls"] == [
        "https://cdn.example.com/enc_img.bin"
    ]

    # 4. Sticker
    assert parsed[3].text == "[表情:比心]"

    # 5. Video card
    assert parsed[4].shared_aweme_id == "7660875690212492466"
    assert parsed[4].shared_media_hint == "video"
    assert parsed[4].shared_canonical_url == "https://www.douyin.com/video/7660875690212492466"
    assert parsed[4].shared_title == "橘猫打呼噜实拍"
    assert parsed[4].shared_author == "养猫人"

    # 6. Note card
    assert parsed[5].shared_aweme_id == "7312345678901234567"
    assert parsed[5].shared_media_hint == "note"
    assert parsed[5].shared_canonical_url == "https://www.douyin.com/note/7312345678901234567"

    # 7. Comment share card
    assert parsed[6].shared_aweme_id == "6914948781100338440"
    assert "这光线绝了" in parsed[6].text

    # 8. Self-shot DM video poster
    assert parsed[7].text == "[私信视频]"
    assert len(parsed[7].encrypted_image_specs) == 1

    # Self message IS included when include_self=True (used by send_text verification)
    self_parsed = parse_dm_message(
        raw_msgs[9], expected_conv_id=conv_id, self_uid="10001", include_self=True
    )
    assert self_parsed is not None and self_parsed.text == "我自己发的"


def test_aes_256_gcm_image_decryption_and_magic_sniff() -> None:
    cryptography_aead = pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead")
    AESGCM = cryptography_aead.AESGCM

    key = os.urandom(32)
    nonce = os.urandom(12)
    fake_jpg = b"\xff\xd8\xff\xe0" + b"JPEGDATA" * 16
    ciphertext = nonce + AESGCM(key).encrypt(nonce, fake_jpg, None)

    plain, ext = decrypt_dm_image_bytes(ciphertext, key.hex())
    assert plain == fake_jpg
    assert ext == ".jpg"

    assert sniff_image_ext(b"\x89PNG\r\n\x1a\nxxxx") == ".png"
    assert sniff_image_ext(b"RIFF\x00\x00\x00\x00WEBPxxxx") == ".webp"
    assert sniff_image_ext(b"\x00\x00\x00\x18ftypisom") == ".mp4"
    assert sniff_image_ext(b"\x00\x00\x00\x18ftypheic") == ".heic"

    with pytest.raises(ValueError):
        decrypt_dm_image_bytes(b"short", key.hex())
    with pytest.raises(ValueError):
        decrypt_dm_image_bytes(ciphertext, "abcd")
