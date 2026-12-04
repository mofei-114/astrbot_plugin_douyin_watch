"""Douyin Web DM client over SharedBrowserManager (imapi polling, DOM paste send, hover-share)."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import random
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from ..models import DmMessage, DmShareCardResult, WatchConfig
from ..transport.base import (
    CaptchaError,
    DouyinNotFoundError,
    DouyinTransportError,
    InvalidDouyinRefError,
    LoginWallError,
)
from ..transport.browser_xhr import detect_block_signal
from ..transport.shared_browser import DOUYIN_CHAT_URL, SharedBrowserManager
from ..url_parser import is_valid_aweme_id
from .imapi_proto import (
    IMAPI_GET_BY_CONVERSATION_URL,
    build_get_by_conversation_request,
    decode_get_by_conversation_response,
    decrypt_dm_image_bytes,
    parse_conv_request_body,
    parse_dm_message,
    sniff_image_ext,
)

logger = logging.getLogger(__name__)

# Case-sensitive selector fallback chains verified in #43 §2 & §3.
SEL_CONV_ITEMS: tuple[str, ...] = (
    '[data-e2e="conversation-item"]',
    'div[class*="conversationConversationItemwrapper"]',
    '[class*="ConversationItemwrapper"]',
)

SEL_CONV_TITLES: tuple[str, ...] = (
    '[data-e2e="conversation-title"]',
    'div[class*="conversationConversationItemtitle"]',
)

SEL_MSG_INPUTS: tuple[str, ...] = (
    '[data-e2e="msg-input"] [contenteditable="true"]',
    'div[class*="messageEditorinputArea"][contenteditable="true"]',
    'div[class*="messageEditorimChatEditorContainer"] [contenteditable="true"]',
    'div[class*="messageMsgInput"] [contenteditable="true"]',
    '[contenteditable="true"]',
)

SEL_SEND_FILE_CONFIRM: tuple[str, ...] = (
    "button.MsgInputSendFileModalbtnSure",
    '[class*="MsgInputSendFileModalbtnSure"]',
)

SEL_VIDEO_SHARE_ICONS: tuple[str, ...] = (
    '[data-e2e="video-share-icon-container"]',
    '[data-e2e="share-icon"]',
)

_DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0"
)

_TIME_LINE_RE = re.compile(
    r"^(?:\d{1,2}:\d{2}|昨天|前天|星期[一二三四五六日天]|\d{1,2}[-/]\d{1,2}|\d{4}[-/]\d{1,2}[-/]\d{1,2})$"
)
_UNREAD_NUM_RE = re.compile(r"^\d{1,3}\+?$")
_TRAILING_SHARE_RE = re.compile(r"\s*(?:分享|捎句话)\s*$")
_TRAILING_BADGE_RE = re.compile(r"\s+\d{1,3}\+?\s*$")


def clean_conversation_title(raw: str) -> str:
    """Strip trailing unread count badges and timestamp lines from a DOM conversation title."""
    if not raw:
        return ""
    lines = [line.strip() for line in str(raw).splitlines() if line.strip()]
    while len(lines) > 1 and (
        _TIME_LINE_RE.match(lines[-1]) or _UNREAD_NUM_RE.match(lines[-1])
    ):
        lines.pop()
    return lines[0] if lines else ""


def match_conversation_title(candidates: list[str], target_name: str) -> int | None:
    """Score exact -> prefix -> substring match; return None if unmatched to prevent wrong-peer send."""
    target = clean_conversation_title(target_name).strip().lower()
    if not target:
        return None
    cleaned = [clean_conversation_title(c).strip().lower() for c in candidates]

    for idx, cand in enumerate(cleaned):
        if cand == target:
            return idx
    for idx, cand in enumerate(cleaned):
        if cand and (cand.startswith(target) or target.startswith(cand)):
            return idx
    for idx, cand in enumerate(cleaned):
        if cand and (target in cand or cand in target):
            return idx
    return None


def parse_share_panel_friend_name(row_text: str) -> str:
    """Normalize a hover-share popup row label into a clean friend nickname."""
    text = " ".join((row_text or "").strip().split())
    text = _TRAILING_SHARE_RE.sub("", text).strip()
    text = _TRAILING_BADGE_RE.sub("", text).strip()
    return text


def chunk_dm_text(text: str, *, max_chars: int = 2000) -> list[str]:
    """Split outgoing DM text cleanly into <= max_chars bubbles."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    limit = max(100, int(max_chars))
    if len(cleaned) <= limit:
        return [cleaned]

    chunks: list[str] = []
    remaining = cleaned
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, limit)
        if split_at < limit // 2:
            split_at = remaining.rfind("。", 0, limit)
            if split_at >= limit // 2:
                split_at += 1
        if split_at < limit // 2:
            split_at = limit
        part = remaining[:split_at].strip()
        if part:
            chunks.append(part)
        remaining = remaining[split_at:].strip()
    return chunks


def convert_image_for_douyin_dm(
    image_bytes_or_path: bytes | str | Path,
) -> tuple[bytes, str, str]:
    """Prepare image bytes for Douyin DM upload, auto-converting WEBP -> PNG via Pillow."""
    if isinstance(image_bytes_or_path, (bytes, bytearray)):
        raw = bytes(image_bytes_or_path)
        src_ext = sniff_image_ext(raw)
    else:
        path = Path(image_bytes_or_path)
        if not path.is_file():
            raise FileNotFoundError(f"DM image file not found: {path}")
        raw = path.read_bytes()
        src_ext = path.suffix.lower() or sniff_image_ext(raw)

    is_webp = src_ext == ".webp" or sniff_image_ext(raw) == ".webp"
    if is_webp:
        with Image.open(io.BytesIO(raw)) as im:
            buf = io.BytesIO()
            im.convert("RGBA").save(buf, format="PNG")
            return buf.getvalue(), "image.png", "image/png"

    ext = sniff_image_ext(raw)
    if ext == ".png":
        return raw, "image.png", "image/png"
    if ext == ".jpg":
        return raw, "image.jpg", "image/jpeg"

    # Normalize uncommon image formats to PNG for guaranteed Douyin DM modal trigger.
    with Image.open(io.BytesIO(raw)) as im:
        buf = io.BytesIO()
        im.convert("RGBA").save(buf, format="PNG")
        return buf.getvalue(), "image.png", "image/png"


class DouyinDmClient:
    """High-level Douyin Web DM client backed by SharedBrowserManager."""

    def __init__(
        self,
        shared_browser: SharedBrowserManager,
        config: WatchConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.shared_browser = shared_browser
        self.config = config or shared_browser.config
        self._http_client = http_client
        self._owns_http = http_client is None
        self.self_uid: str = ""
        self.self_nickname: str = ""
        self.conv_cache: dict[str, tuple[str, int]] = {}
        self._last_bubble_sent_at: float = 0.0

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                headers={"User-Agent": _DESKTOP_UA},
                follow_redirects=True,
                timeout=self.config.http_timeout_s,
            )
            self._owns_http = True
        return self._http_client

    async def close(self) -> None:
        """Close owned HTTP client (does NOT close the shared browser manager)."""
        if self._http_client is not None and self._owns_http:
            await self._http_client.aclose()
            self._http_client = None

    @property
    def is_ready(self) -> bool:
        return (
            not self.shared_browser.is_closed()
            and self.shared_browser.is_logged_in
            and not self.shared_browser.captcha_tripped
        )

    # ------------------------------------------------------------------
    # Chat Readiness & Conversation Resolution
    # ------------------------------------------------------------------

    async def _check_page_captcha_locked(self, page: Any) -> None:
        hit = await self.shared_browser._page_has_captcha(page)
        if hit:
            self.shared_browser.mark_captcha(hit)
            raise CaptchaError(hit)

    async def _hydrate_self_user_info_locked(
        self,
        page: Any,
        *,
        wait_s: float = 2.5,
        poll_interval_s: float = 0.25,
    ) -> tuple[str, str]:
        """Read `self_uid`/`self_nickname`, waiting briefly for `/chat` store hydration."""
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            uid, nick = await self.shared_browser._read_self_user_info(page)
            if uid:
                self.self_uid = uid
            if nick:
                self.self_nickname = nick
            if self.self_uid or time.monotonic() >= deadline:
                return self.self_uid, self.self_nickname
            await asyncio.sleep(max(0.02, float(poll_interval_s)))

    async def ensure_chat_ready(
        self,
        *,
        self_uid_wait_s: float = 2.5,
        self_uid_poll_s: float = 0.25,
    ) -> tuple[str, str]:
        """Ensure Tab 0 is on `/chat`, logged in, captcha-free, and load `self_uid`/`self_nickname`."""
        async with self.shared_browser.chat_tab(ensure_url=True) as page:
            await self._check_page_captcha_locked(page)
            if not await self.shared_browser._check_login_cookies_locked():
                raise LoginWallError(
                    "Douyin DM session is not logged in (missing non-empty sessionid cookie)."
                )
            self.shared_browser.set_dm_pinned(True)
            return await self._hydrate_self_user_info_locked(
                page,
                wait_s=0.0 if self.self_uid else self_uid_wait_s,
                poll_interval_s=self_uid_poll_s,
            )

    async def _list_and_click_conversation_locked(
        self, page: Any, friend_name: str
    ) -> str:
        """Find target conversation in DOM with strict match guard and click it."""
        titles_result = await page.evaluate(
            """(args) => {
                const itemSels = args.itemSels;
                const titleSels = args.titleSels;
                let items = [];
                for (const sel of itemSels) {
                    const found = Array.from(document.querySelectorAll(sel));
                    if (found.length > 0) { items = found; break; }
                }
                return items.map((el, idx) => {
                    let titleText = '';
                    for (const tsel of titleSels) {
                        const tn = el.querySelector(tsel);
                        if (tn && tn.innerText) { titleText = tn.innerText; break; }
                    }
                    if (!titleText) titleText = el.innerText || '';
                    return {idx, title: titleText};
                });
            }""",
            {"itemSels": list(SEL_CONV_ITEMS), "titleSels": list(SEL_CONV_TITLES)},
        )
        entries = list(titles_result or [])
        candidates = [str(e.get("title") or "") for e in entries if isinstance(e, Mapping)]
        matched_idx = match_conversation_title(candidates, friend_name)
        if matched_idx is None:
            raise DouyinNotFoundError(
                f"Conversation {friend_name!r} not found in visible /chat list "
                f"(candidates={len(candidates)})"
            )

        clicked = await page.evaluate(
            """(args) => {
                for (const sel of args.itemSels) {
                    const found = Array.from(document.querySelectorAll(sel));
                    if (found.length > args.index) {
                        found[args.index].click();
                        return true;
                    }
                }
                return false;
            }""",
            {"itemSels": list(SEL_CONV_ITEMS), "index": matched_idx},
        )
        if not clicked:
            raise DouyinNotFoundError(
                f"Failed to click matched conversation index {matched_idx} for {friend_name!r}"
            )
        return clean_conversation_title(candidates[matched_idx])

    async def resolve_conversation(
        self,
        friend_name: str,
        *,
        force_refresh: bool = False,
        capture_timeout_s: float = 6.0,
    ) -> tuple[str, int]:
        """Resolve and cache `(real_conv_id, short_id)` by clicking the conversation once."""
        key = friend_name.strip()
        if not key:
            raise InvalidDouyinRefError("Conversation friend_name must not be empty.")
        if not force_refresh and key in self.conv_cache:
            return self.conv_cache[key]

        async with self.shared_browser.chat_tab(ensure_url=True) as page:
            await self._check_page_captcha_locked(page)
            if not await self.shared_browser._check_login_cookies_locked():
                raise LoginWallError("Douyin DM session is not logged in.")

            for attempt in range(2):
                captured: list[tuple[str, int]] = []
                got_event = asyncio.Event()

                def _on_request(req: Any) -> None:
                    try:
                        method = str(getattr(req, "method", "") or "").upper()
                        url = str(getattr(req, "url", "") or "")
                        if method != "POST" or "get_by_conversation" not in url:
                            return
                        raw_buf = getattr(req, "post_data_buffer", None)
                        if isinstance(raw_buf, (bytes, bytearray)):
                            parsed = parse_conv_request_body(bytes(raw_buf))
                            if parsed is not None:
                                captured.append(parsed)
                                got_event.set()
                    except Exception:
                        return

                page.on("request", _on_request)
                try:
                    await self._list_and_click_conversation_locked(page, key)
                    try:
                        await asyncio.wait_for(got_event.wait(), timeout=capture_timeout_s)
                    except asyncio.TimeoutError:
                        pass
                finally:
                    rem = getattr(page, "remove_listener", None)
                    if callable(rem):
                        try:
                            rem("request", _on_request)
                        except Exception:
                            pass

                if captured:
                    self.conv_cache[key] = captured[0]
                    return captured[0]

                # SDK cached the conversation in memory; reload /chat once and retry.
                if attempt == 0:
                    await page.goto(
                        DOUYIN_CHAT_URL,
                        wait_until="domcontentloaded",
                        timeout=int(self.config.browser_nav_timeout_s * 1000),
                    )
                    await asyncio.sleep(1.0)

        raise DouyinNotFoundError(
            f"Could not capture get_by_conversation (real_conv_id, short_id) for {friend_name!r}"
        )

    # ------------------------------------------------------------------
    # In-Page imapi Protobuf Polling (#43 §1)
    # ------------------------------------------------------------------

    async def _post_imapi_in_page_locked(self, page: Any, req_bytes: bytes) -> bytes:
        req_b64 = base64.b64encode(req_bytes).decode("ascii")
        resp_b64 = await page.evaluate(
            """async (args) => {
                const raw = atob(args.reqB64);
                const body = new Uint8Array(raw.length);
                for (let i = 0; i < raw.length; i++) body[i] = raw.charCodeAt(i);
                return await new Promise((resolve, reject) => {
                    const xhr = new XMLHttpRequest();
                    xhr.open('POST', args.url, true);
                    xhr.responseType = 'arraybuffer';
                    xhr.withCredentials = true;
                    xhr.setRequestHeader('Content-Type', 'application/x-protobuf');
                    xhr.setRequestHeader('Accept', 'application/x-protobuf');
                    xhr.onload = () => {
                        if (xhr.status < 200 || xhr.status >= 300) {
                            reject(new Error('imapi HTTP ' + xhr.status));
                            return;
                        }
                        const bytes = new Uint8Array(xhr.response || new ArrayBuffer(0));
                        let bin = '';
                        const chunk = 8192;
                        for (let i = 0; i < bytes.length; i += chunk) {
                            bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
                        }
                        resolve(btoa(bin));
                    };
                    xhr.onerror = () => reject(new Error('imapi network error'));
                    xhr.send(body);
                });
            }""",
            {"url": IMAPI_GET_BY_CONVERSATION_URL, "reqB64": req_b64},
        )
        if not resp_b64:
            return b""
        return base64.b64decode(str(resp_b64))

    async def _read_nickname_map_locked(self, page: Any) -> dict[str, str]:
        try:
            raw_map = await page.evaluate(
                """() => {
                    const out = {};
                    const store = window.userInfoStore && window.userInfoStore.usersInfoMap;
                    const data = store && (store.data_ || store);
                    if (data && typeof data.forEach === 'function') {
                        data.forEach((v, k) => {
                            const nick = v && (v.nickname || v.nickName || (v.value && v.value.nickname));
                            if (nick) out[String(k)] = String(nick);
                        });
                    } else if (data && typeof data === 'object') {
                        for (const [k, v] of Object.entries(data)) {
                            const nick = v && (v.nickname || v.nickName);
                            if (nick) out[String(k)] = String(nick);
                        }
                    }
                    return out;
                }"""
            )
            if isinstance(raw_map, Mapping):
                return {str(k): str(v) for k, v in raw_map.items() if v}
        except Exception:
            pass
        return {}

    async def _decrypt_message_images(self, msg: DmMessage) -> None:
        if not msg.encrypted_image_specs:
            return
        client = self._get_http_client()
        for spec in msg.encrypted_image_specs:
            urls = list(spec.get("urls") or ())
            skey = str(spec.get("skey") or "")
            if not urls or not skey:
                continue
            for url in urls:
                try:
                    resp = await client.get(url, timeout=self.config.http_timeout_s)
                    if resp.status_code != 200 or len(resp.content) <= 12:
                        continue
                    plain, ext = decrypt_dm_image_bytes(resp.content, skey)
                    msg.image_bytes_list.append((plain, ext))
                    break
                except Exception as exc:
                    logger.debug("DM image download/decrypt failed for %s: %s", url, exc)
                    continue

    async def poll_conversation(
        self,
        friend_name: str,
        *,
        since_server_id: int = 0,
        limit: int = 50,
        decrypt_images: bool = True,
        include_self: bool = False,
    ) -> list[DmMessage]:
        """Poll `imapi` in-page for new messages in a whitelisted conversation."""
        await self.ensure_chat_ready()
        real_conv_id, short_id = await self.resolve_conversation(friend_name)
        req_bytes = build_get_by_conversation_request(
            real_conv_id, short_id, limit=limit
        )

        async with self.shared_browser.chat_tab(ensure_url=True) as page:
            await self._check_page_captcha_locked(page)
            if not self.self_uid:
                await self._hydrate_self_user_info_locked(
                    page, wait_s=1.0, poll_interval_s=0.2
                )
            resp_bytes = await self._post_imapi_in_page_locked(page, req_bytes)
            nickname_map = await self._read_nickname_map_locked(page)

        if not include_self and not self.self_uid:
            logger.warning(
                "Douyin DM self_uid is still empty for conversation %r; "
                "failing closed to prevent bot echo loop.",
                friend_name,
            )
            return []

        raw_msgs, _next_ts, _has_more = decode_get_by_conversation_response(resp_bytes)

        # Invalidate cached conv mapping if non-empty response has 0 matching conv_id rows.
        if raw_msgs and all(
            str(m.get("conv_id") or "") not in ("", real_conv_id) for m in raw_msgs
        ):
            self.conv_cache.pop(friend_name.strip(), None)
            return []

        parsed: list[DmMessage] = []
        for raw in raw_msgs:
            msg = parse_dm_message(
                raw,
                expected_conv_id=real_conv_id,
                self_uid=self.self_uid,
                nickname_lookup=nickname_map,
                include_self=include_self,
            )
            if msg is None:
                continue
            if msg.server_id <= since_server_id:
                continue
            if not msg.sender_nickname and msg.sender_uid != self.self_uid:
                msg.sender_nickname = friend_name.strip()
            parsed.append(msg)

        parsed.sort(key=lambda m: (m.created_at_ms, m.server_id))
        if decrypt_images:
            for msg in parsed:
                await self._decrypt_message_images(msg)
        return parsed

    # ------------------------------------------------------------------
    # Outbound /chat Text & Image Send (#43 §2)
    # ------------------------------------------------------------------

    async def _find_editor_selector_locked(self, page: Any) -> str:
        found = await page.evaluate(
            """(sels) => {
                for (const sel of sels) {
                    const el = document.querySelector(sel);
                    if (el) return sel;
                }
                return '';
            }""",
            list(SEL_MSG_INPUTS),
        )
        if not found:
            raise DouyinTransportError("Douyin /chat message input editor not found")
        return str(found)

    async def _paste_text_into_editor_locked(
        self, page: Any, editor_sel: str, text: str
    ) -> None:
        loc = page.locator(editor_sel).first
        await loc.click()
        await page.keyboard.press("ControlOrMeta+a")
        await page.keyboard.press("Backspace")
        await asyncio.sleep(0.15)

        dispatched = await page.evaluate(
            """(args) => {
                const el = document.querySelector(args.sel);
                if (!el) return false;
                el.focus();
                try {
                    const dt = new DataTransfer();
                    dt.setData('text/plain', args.text);
                    const ev = new ClipboardEvent('paste', {
                        clipboardData: dt,
                        bubbles: true,
                        cancelable: true,
                    });
                    el.dispatchEvent(ev);
                    return (el.innerText || '').trim().length > 0;
                } catch (e) {
                    return false;
                }
            }""",
            {"sel": editor_sel, "text": text},
        )
        if not dispatched:
            # Fallback: Playwright/CDP insert_text (NEVER document.execCommand('insertText')).
            await page.keyboard.insert_text(text)

    async def _verify_text_delivered_locked(
        self, page: Any, friend_name: str, chunk: str
    ) -> bool:
        needle = chunk[:20].strip()
        if not needle:
            return True
        cached = self.conv_cache.get(friend_name.strip())
        if cached is not None:
            real_conv_id, short_id = cached
            try:
                req = build_get_by_conversation_request(real_conv_id, short_id, limit=15)
                resp_bytes = await self._post_imapi_in_page_locked(page, req)
                raw_msgs, _, _ = decode_get_by_conversation_response(resp_bytes)
                for raw in reversed(raw_msgs):
                    parsed = parse_dm_message(
                        raw,
                        expected_conv_id=real_conv_id,
                        self_uid=self.self_uid,
                        include_self=True,
                    )
                    if parsed is None:
                        continue
                    if self.self_uid and parsed.sender_uid != self.self_uid:
                        continue
                    if needle in parsed.text:
                        return True
            except Exception as exc:
                logger.debug("imapi delivery verification fallback to DOM: %s", exc)

        # DOM fallback: check recent outgoing message bubble text.
        try:
            dom_ok = await page.evaluate(
                """(needle) => {
                    const boxes = Array.from(
                        document.querySelectorAll('div[class*="messageMessageBoxmessageBox"]')
                    ).slice(-6);
                    return boxes.some((b) => (b.innerText || '').includes(needle));
                }""",
                needle,
            )
            return bool(dom_ok)
        except Exception:
            return False

    async def send_text(
        self,
        friend_name: str,
        text: str,
        *,
        verify_delivery: bool = True,
        inter_bubble_sleep: bool = True,
    ) -> bool:
        """Send text to a target Douyin DM friend with chunking, pacing, and imapi verification."""
        chunks = chunk_dm_text(text, max_chars=2000)
        if not chunks:
            return False

        await self.ensure_chat_ready()
        async with self.shared_browser.chat_tab(ensure_url=True) as page:
            await self._check_page_captcha_locked(page)
            await self._list_and_click_conversation_locked(page, friend_name)
            editor_sel = await self._find_editor_selector_locked(page)

            all_ok = True
            for chunk in chunks:
                if inter_bubble_sleep and self._last_bubble_sent_at > 0:
                    min_d = self.config.dm_inter_bubble_delay_min_s
                    max_d = max(min_d, self.config.dm_inter_bubble_delay_max_s)
                    target_gap = random.uniform(min_d, max_d)
                    elapsed = time.monotonic() - self._last_bubble_sent_at
                    if elapsed < target_gap:
                        await asyncio.sleep(target_gap - elapsed)

                await self._paste_text_into_editor_locked(page, editor_sel, chunk)
                await page.keyboard.press("Enter")
                self._last_bubble_sent_at = time.monotonic()
                await asyncio.sleep(1.3)

                if verify_delivery:
                    delivered = await self._verify_text_delivered_locked(
                        page, friend_name, chunk
                    )
                    if not delivered:
                        all_ok = False
            return all_ok

    async def send_image(
        self,
        friend_name: str,
        image_bytes_or_path: bytes | str | Path,
    ) -> bool:
        """Send an image in Douyin DM (auto-converting WEBP -> PNG via Pillow)."""
        img_bytes, filename, mime_type = convert_image_for_douyin_dm(image_bytes_or_path)
        img_b64 = base64.b64encode(img_bytes).decode("ascii")

        await self.ensure_chat_ready()
        async with self.shared_browser.chat_tab(ensure_url=True) as page:
            await self._check_page_captcha_locked(page)
            await self._list_and_click_conversation_locked(page, friend_name)
            editor_sel = await self._find_editor_selector_locked(page)
            await page.locator(editor_sel).first.click()

            await page.evaluate(
                """(args) => {
                    const el = document.querySelector(args.sel);
                    if (!el) return false;
                    el.focus();
                    const raw = atob(args.b64);
                    const arr = new Uint8Array(raw.length);
                    for (let i = 0; i < raw.length; i++) arr[i] = raw.charCodeAt(i);
                    const file = new File([arr], args.filename, {type: args.mime});
                    const dt = new DataTransfer();
                    dt.items.add(file);
                    const ev = new ClipboardEvent('paste', {
                        clipboardData: dt,
                        bubbles: true,
                        cancelable: true,
                    });
                    el.dispatchEvent(ev);
                    return true;
                }""",
                {
                    "sel": editor_sel,
                    "b64": img_b64,
                    "filename": filename,
                    "mime": mime_type,
                },
            )

            # Wait up to 10s for confirm modal button and click it.
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                for sel in SEL_SEND_FILE_CONFIRM:
                    try:
                        loc = page.locator(sel)
                        if await loc.count() > 0:
                            btn = loc.first if hasattr(loc, "first") else loc
                            await btn.click(timeout=3000)
                            await asyncio.sleep(1.3)
                            return True
                    except Exception:
                        continue
                get_by_role = getattr(page, "get_by_role", None)
                if callable(get_by_role):
                    try:
                        btn = get_by_role("button", name="发送")
                        if await btn.count() > 0:
                            await btn.first.click(timeout=3000)
                            await asyncio.sleep(1.3)
                            return True
                    except Exception:
                        pass
                await asyncio.sleep(0.3)

            return False

    # ------------------------------------------------------------------
    # Native Video Card Hover-Share Flow (#43 §3)
    # ------------------------------------------------------------------

    async def share_video_card(
        self,
        aweme_id: str,
        target_friend_name: str,
        *,
        poll_interval_s: float = 1.0,
        page_wait_s: float = 15.0,
        hover_wait_s: float = 2.5,
        confirm_wait_s: float = 2.5,
    ) -> DmShareCardResult:
        """Share a native clickable Douyin video card via `/video/{id}` hover-share popup.

        Uses ephemeral Tab 1 under `shared_browser.temp_tab()` (never disturbs Tab 0 `/chat`),
        hovers `[data-e2e="video-share-icon-container"]` (NEVER clicks), skips `self_nickname`,
        clicks exact matched friend's leaf `分享`, and verifies flip to `捎句话`.
        """
        friend = (target_friend_name or "").strip()
        if not is_valid_aweme_id(aweme_id):
            return DmShareCardResult(
                ok=False,
                aweme_id=str(aweme_id or ""),
                target_friend=friend,
                error="INVALID_AWEME_ID",
                fallback_recommended=False,
            )
        if not friend:
            return DmShareCardResult(
                ok=False,
                aweme_id=aweme_id,
                target_friend="",
                error="MISSING_TARGET_FRIEND",
                fallback_recommended=True,
            )

        video_url = f"https://www.douyin.com/video/{aweme_id}"
        self_nick = (self.self_nickname or self.shared_browser.self_nickname or "").strip()

        async with self.shared_browser.temp_tab(
            viewport={"width": 1440, "height": 900}
        ) as tab:
            if not await self.shared_browser._check_login_cookies_locked():
                return DmShareCardResult(
                    ok=False,
                    aweme_id=aweme_id,
                    target_friend=friend,
                    error="NOT_LOGGED_IN",
                    fallback_recommended=True,
                )

            try:
                await tab.goto(
                    video_url,
                    wait_until="domcontentloaded",
                    timeout=int(self.config.browser_nav_timeout_s * 1000),
                )
            except Exception as exc:
                return DmShareCardResult(
                    ok=False,
                    aweme_id=aweme_id,
                    target_friend=friend,
                    error=f"NAV_FAILED:{exc}",
                    fallback_recommended=True,
                )

            # Step 1: Wait for /video/ URL stability and share icon bounding box.
            share_center: tuple[float, float] | None = None
            non_video_streak = 0
            deadline = time.monotonic() + float(page_wait_s)

            while time.monotonic() < deadline:
                cur_url = str(getattr(tab, "url", "") or "")
                block_kind, block_reason = detect_block_signal(url=cur_url)
                if block_kind == "captcha":
                    self.shared_browser.mark_captcha(block_reason)
                    raise CaptchaError(block_reason)
                captcha_dom = await self.shared_browser._page_has_captcha(tab)
                if captcha_dom:
                    self.shared_browser.mark_captcha(captcha_dom)
                    raise CaptchaError(captcha_dom)

                if "/video/" not in cur_url:
                    non_video_streak += 1
                    if non_video_streak >= 3:
                        return DmShareCardResult(
                            ok=False,
                            aweme_id=aweme_id,
                            target_friend=friend,
                            error="VIDEO_UNAVAILABLE",
                            fallback_recommended=True,
                        )
                else:
                    non_video_streak = 0
                    box = await tab.evaluate(
                        """(sels) => {
                            for (const sel of sels) {
                                const el = document.querySelector(sel);
                                if (!el) continue;
                                const r = el.getBoundingClientRect();
                                if (r && r.width > 0 && r.height > 0) {
                                    return {cx: r.left + r.width / 2, cy: r.top + r.height / 2};
                                }
                            }
                            return null;
                        }""",
                        list(SEL_VIDEO_SHARE_ICONS),
                    )
                    if isinstance(box, Mapping) and box.get("cx") and box.get("cy"):
                        share_center = (float(box["cx"]), float(box["cy"]))
                        break

                await asyncio.sleep(max(0.05, float(poll_interval_s)))

            if share_center is None:
                return DmShareCardResult(
                    ok=False,
                    aweme_id=aweme_id,
                    target_friend=friend,
                    error="SHARE_ICON_NOT_FOUND",
                    fallback_recommended=True,
                )

            # Step 2: Open share popup via HOVER (mouse.move ONLY — never click!).
            panel_open = False
            cx, cy = share_center
            for _ in range(3):
                await tab.mouse.move(100, 100)
                await asyncio.sleep(min(0.6, max(0.05, hover_wait_s * 0.25)))
                await tab.mouse.move(cx, cy)
                await asyncio.sleep(max(0.05, float(hover_wait_s)))
                panel_open = bool(
                    await tab.evaluate(
                        """() => {
                            const divs = Array.from(document.querySelectorAll('div'));
                            return divs.some((d) => {
                                const st = window.getComputedStyle(d);
                                if (st.position !== 'fixed' && st.position !== 'absolute') return false;
                                const r = d.getBoundingClientRect();
                                if (r.width < 150 || r.width > 700 || r.height < 100) return false;
                                const txt = d.innerText || '';
                                return /分享给朋友|复制链接/.test(txt);
                            });
                        }"""
                    )
                )
                if panel_open:
                    break

            if not panel_open:
                return DmShareCardResult(
                    ok=False,
                    aweme_id=aweme_id,
                    target_friend=friend,
                    error="PANEL_NOT_OPEN",
                    fallback_recommended=True,
                )

            # Step 3 & 4: Match target friend row (skipping self_nickname!), click 分享, verify flip to 捎句话.
            for _ in range(3):
                click_result = await tab.evaluate(
                    """(args) => {
                        const target = args.target.toLowerCase();
                        const selfNick = args.selfNick.toLowerCase();
                        const divs = Array.from(document.querySelectorAll('div'));
                        const panel = divs.find((d) => {
                            const st = window.getComputedStyle(d);
                            if (st.position !== 'fixed' && st.position !== 'absolute') return false;
                            const r = d.getBoundingClientRect();
                            if (r.width < 150 || r.width > 700 || r.height < 100) return false;
                            return /分享给朋友|复制链接/.test(d.innerText || '');
                        });
                        if (!panel) return {status: 'PANEL_LOST'};
                        const nodes = Array.from(panel.querySelectorAll('*'));
                        const leaves = nodes.filter((el) => {
                            if (el.children && el.children.length > 0) return false;
                            const txt = (el.innerText || '').trim();
                            if (txt !== '分享' && txt !== '捎句话') return false;
                            const r = el.getBoundingClientRect();
                            return r.width > 0 && r.height > 0;
                        });
                        for (const leaf of leaves) {
                            let cur = leaf.parentElement;
                            let rowText = '';
                            for (let depth = 0; depth < 4 && cur; depth++) {
                                const t = (cur.innerText || '').trim().replace(/\\s+/g, ' ');
                                if (t.length > 2 && t.length < 40) {
                                    rowText = t;
                                    break;
                                }
                                cur = cur.parentElement;
                            }
                            const cleaned = rowText
                                .replace(/\\s*(?:分享|捎句话)\\s*$/, '')
                                .replace(/\\s+\\d{1,3}\\+?\\s*$/, '')
                                .trim();
                            if (!cleaned) continue;
                            if (selfNick && cleaned.toLowerCase() === selfNick) continue;
                            if (cleaned.toLowerCase() === target) {
                                const label = (leaf.innerText || '').trim();
                                if (label === '捎句话') {
                                    return {status: 'ALREADY_SENT', matched: cleaned};
                                }
                                leaf.click();
                                return {status: 'CLICKED', matched: cleaned};
                            }
                        }
                        return {status: 'FRIEND_NOT_FOUND'};
                    }""",
                    {"target": friend, "selfNick": self_nick},
                )
                status = str((click_result or {}).get("status") or "")
                if status == "ALREADY_SENT":
                    return DmShareCardResult(
                        ok=True,
                        aweme_id=aweme_id,
                        target_friend=friend,
                        mode="card",
                    )
                if status == "FRIEND_NOT_FOUND":
                    return DmShareCardResult(
                        ok=False,
                        aweme_id=aweme_id,
                        target_friend=friend,
                        error="FRIEND_NOT_FOUND",
                        fallback_recommended=True,
                    )
                if status == "PANEL_LOST":
                    return DmShareCardResult(
                        ok=False,
                        aweme_id=aweme_id,
                        target_friend=friend,
                        error="PANEL_LOST",
                        fallback_recommended=True,
                    )

                await asyncio.sleep(max(0.05, float(confirm_wait_s)))
                confirmed = bool(
                    await tab.evaluate(
                        """(args) => {
                            const target = args.target.toLowerCase();
                            const selfNick = args.selfNick.toLowerCase();
                            const divs = Array.from(document.querySelectorAll('div'));
                            const panel = divs.find((d) => {
                                const st = window.getComputedStyle(d);
                                if (st.position !== 'fixed' && st.position !== 'absolute') return false;
                                const r = d.getBoundingClientRect();
                                if (r.width < 150 || r.width > 700 || r.height < 100) return false;
                                return /分享给朋友|复制链接/.test(d.innerText || '');
                            });
                            if (!panel) return false;
                            const leaves = Array.from(panel.querySelectorAll('*')).filter(
                                (el) => (!el.children || el.children.length === 0) && (el.innerText || '').trim() === '捎句话'
                            );
                            for (const leaf of leaves) {
                                let cur = leaf.parentElement;
                                for (let depth = 0; depth < 4 && cur; depth++) {
                                    const t = (cur.innerText || '').trim().replace(/\\s+/g, ' ');
                                    const cleaned = t
                                        .replace(/\\s*(?:分享|捎句话)\\s*$/, '')
                                        .replace(/\\s+\\d{1,3}\\+?\\s*$/, '')
                                        .trim();
                                    if (selfNick && cleaned.toLowerCase() === selfNick) break;
                                    if (cleaned.toLowerCase() === target) return true;
                                    cur = cur.parentElement;
                                }
                            }
                            return false;
                        }""",
                        {"target": friend, "selfNick": self_nick},
                    )
                )
                if confirmed:
                    return DmShareCardResult(
                        ok=True,
                        aweme_id=aweme_id,
                        target_friend=friend,
                        mode="card",
                    )

            return DmShareCardResult(
                ok=False,
                aweme_id=aweme_id,
                target_friend=friend,
                error="SHARE_CONFIRM_TIMEOUT",
                fallback_recommended=True,
            )
