"""Unified single-instance Patchright + Edge browser manager for XHR and Douyin DM.

Owns ONE persistent Patchright + system Edge (`channel="msedge"`) browser context
with an isolated `user_data_dir`, serialized by ONE `asyncio.Lock` to protect
RAM (~350-600 MB vs dual-Edge crash loops) and prevent silent DM drops:
- Tab 0 (`chat_page`): persistent `https://www.douyin.com/chat` tab when DM is active
- Tab 1 (`temp_tab`): ephemeral tab opened on demand for XHR browse/search or
  `/video/{id}` hover-share, ALWAYS closed in `finally:`.
- Remote QR login capture (`capture_login_qr` + `wait_for_login_session`) and
  cookie import (`import_cookies`) without requiring RDP.
- Scheduled daily quiet-hour recycle + RSS/run-count cap + child process cleanup.
- Strict zero-CAPTCHA-bypass policy: immediately raises `CaptchaError` on detection.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from ..models import DmLoginResult, HealthStatus, WatchConfig
from .base import BrowserUnavailableError, CaptchaError

logger = logging.getLogger(__name__)

DOUYIN_HOME_URL = "https://www.douyin.com/"
DOUYIN_CHAT_URL = "https://www.douyin.com/chat"
TRUST_LOGIN_CANCEL_SEL = "button.trust-login-dialog-button-cancel"

CAPTCHA_DOM_SELECTORS: tuple[str, ...] = (
    'iframe[src*="captcha"]',
    'iframe[src*="verifycenter"]',
    'div[class*="captcha"]',
    'div[class*="verify"]',
    'div[id*="captcha"]',
)

QR_CONTAINER_SELECTORS: tuple[str, ...] = (
    'img[src*="qrcode"]',
    'canvas[class*="qrcode"]',
    'div[class*="qrcode"]',
    'div[class*="QrCode"]',
    'div[class*="login-modal"]',
    'div[class*="web-login"]',
)

_CAPTCHA_URL_HINTS: tuple[str, ...] = (
    "verifycenter",
    "captcha",
    "secsdk",
    "baxia",
    "ttwid_verify",
    "rmc.bytedance.com/verify",
)

_SAMESITE_MAP: dict[str, str] = {
    "strict": "Strict",
    "lax": "Lax",
    "none": "None",
    "no_restriction": "None",
    "unspecified": "Lax",
}


def parse_cookies(raw_cookie_str: str) -> list[dict[str, Any]]:
    """Parse DevTools JSON cookie array OR `k=v; k=v` header string for Patchright."""
    text = (raw_cookie_str or "").strip()
    if not text:
        return []

    parsed_list: list[dict[str, Any]] = []
    if text.startswith("[") or text.startswith("{"):
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, Mapping) and isinstance(decoded.get("cookies"), list):
            decoded = decoded["cookies"]
        if isinstance(decoded, list):
            for entry in decoded:
                if not isinstance(entry, Mapping):
                    continue
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                value = str(entry.get("value") if entry.get("value") is not None else "")
                domain = str(entry.get("domain") or ".douyin.com").strip() or ".douyin.com"
                path = str(entry.get("path") or "/").strip() or "/"
                cookie: dict[str, Any] = {
                    "name": name,
                    "value": value,
                    "domain": domain,
                    "path": path,
                }
                if "httpOnly" in entry:
                    cookie["httpOnly"] = bool(entry["httpOnly"])
                if "secure" in entry:
                    cookie["secure"] = bool(entry["secure"])
                raw_ss = str(entry.get("sameSite") or "").strip().lower()
                if raw_ss in _SAMESITE_MAP:
                    cookie["sameSite"] = _SAMESITE_MAP[raw_ss]
                exp = entry.get("expires", entry.get("expirationDate"))
                if exp is not None:
                    try:
                        exp_f = float(exp)
                        if exp_f > 0:
                            cookie["expires"] = exp_f
                    except (TypeError, ValueError):
                        pass
                parsed_list.append(cookie)
            return parsed_list

    # Header string format: `k1=v1; k2=v2` (strip optional leading `Cookie:`).
    if text.lower().startswith("cookie:"):
        text = text.split(":", 1)[1].strip()
    for part in text.split(";"):
        chunk = part.strip()
        if not chunk or "=" not in chunk:
            continue
        name, value = chunk.split("=", 1)
        name = name.strip()
        if not name:
            continue
        parsed_list.append(
            {
                "name": name,
                "value": value.strip(),
                "domain": ".douyin.com",
                "path": "/",
            }
        )
    return parsed_list


def _import_patchright_async() -> Callable[[], Any]:
    try:
        from patchright.async_api import async_playwright  # type: ignore[import-not-found]
    except ImportError as exc:
        raise BrowserUnavailableError(
            "patchright is not installed. Install the Python wheel (`uv pip install patchright`) "
            "and bind system Edge (`channel='msedge'`) without downloading bundled Chromium."
        ) from exc
    return async_playwright


def _has_valid_sessionid(cookies: Any) -> bool:
    if not isinstance(cookies, list):
        return False
    for c in cookies:
        if not isinstance(c, Mapping):
            continue
        if c.get("name") == "sessionid" and bool(str(c.get("value") or "").strip()):
            return True
    return False


class SharedBrowserManager:
    """Single-instance persistent Patchright + Edge manager shared by XHR and DM."""

    def __init__(
        self,
        config: WatchConfig | None = None,
        *,
        playwright_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] | None = None,
        now_dt_fn: Callable[[], datetime] | None = None,
        rss_provider: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or WatchConfig()
        self._playwright_factory = playwright_factory
        self._clock = clock or time.time
        self._now_dt_fn = now_dt_fn or datetime.now
        self._rss_provider = rss_provider

        self.lock = asyncio.Lock()
        self._pw_manager: Any = None
        self._playwright: Any = None
        self._context: Any = None
        self._chat_page: Any = None
        self._login_page: Any = None
        self._idle_task: asyncio.Task[None] | None = None

        self.is_shutting_down: bool = False
        self.is_logged_in: bool = False
        self.captcha_tripped: bool = False
        self.captcha_reason: str = ""
        self.self_uid: str = ""
        self.self_nickname: str = ""
        self.last_recycle_at: float = 0.0
        self.runs_since_start: int = 0
        self._dm_pinned: bool = False
        self._last_daily_recycle_date: str = ""
        self._browser_pid: int | None = None

    # ------------------------------------------------------------------
    # Liveness & Status Contract (private_companion v7.5.2 compatible)
    # ------------------------------------------------------------------

    def is_closed(self) -> bool:
        """Return True if shutting down, tripped by captcha, or context not open."""
        if self.is_shutting_down or self.captcha_tripped:
            return True
        if self._context is None:
            return True
        browser = getattr(self._context, "browser", None)
        if browser is not None:
            is_conn = getattr(browser, "is_connected", None)
            if callable(is_conn):
                try:
                    if not is_conn():
                        return True
                except Exception:
                    return True
        return False

    def mark_captcha(self, reason: str) -> None:
        self.captcha_tripped = True
        self.captcha_reason = reason[:300]

    def clear_captcha(self) -> None:
        self.captcha_tripped = False
        self.captcha_reason = ""

    def set_dm_pinned(self, pinned: bool) -> None:
        """When pinned, idle auto-close keeps Tab 0 warm for active DM polling."""
        self._dm_pinned = bool(pinned)
        if pinned:
            self._cancel_idle_timer()

    def _resolve_user_data_dir(self) -> Path:
        configured = (self.config.browser_user_data_dir or "").strip()
        if configured:
            profile_dir = Path(configured)
        else:
            profile_dir = (
                Path(tempfile.gettempdir()) / "astrbot_douyin_watch_edge_profile"
            )
        normalized = str(profile_dir).lower().replace("/", "\\")
        if normalized.endswith("\\microsoft\\edge\\user data") or (
            "\\microsoft\\edge\\user data\\default" in normalized
        ):
            raise BrowserUnavailableError(
                "Refusing to launch against system Edge's default profile; "
                "configure an isolated browser_user_data_dir."
            )
        profile_dir.mkdir(parents=True, exist_ok=True)
        return profile_dir

    def _cancel_idle_timer(self) -> None:
        if self._idle_task is not None and not self._idle_task.done():
            self._idle_task.cancel()
        self._idle_task = None

    def _schedule_idle_close(self) -> None:
        self._cancel_idle_timer()
        if self._dm_pinned or self._context is None or self.is_shutting_down:
            return
        idle_s = float(self.config.browser_idle_close_s)
        if idle_s <= 0:
            return

        async def _watcher() -> None:
            try:
                await asyncio.sleep(idle_s)
                async with self.lock:
                    if not self._dm_pinned:
                        await self._teardown_locked()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.debug("SharedBrowserManager idle teardown error: %s", exc)

        self._idle_task = asyncio.create_task(_watcher())

    def _estimate_rss_mb(self) -> float:
        if self._rss_provider is not None:
            try:
                return float(self._rss_provider())
            except Exception:
                return 0.0
        if self._browser_pid is None:
            return 0.0
        try:
            import psutil  # type: ignore[import-not-found]

            proc = psutil.Process(self._browser_pid)
            total = proc.memory_info().rss
            for child in proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except Exception:
                    continue
            return total / (1024 * 1024)
        except Exception:
            return 0.0

    def _reap_browser_pid(self) -> None:
        pid = self._browser_pid
        self._browser_pid = None
        if pid is None or pid <= 0 or pid == os.getpid():
            return
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    check=False,
                )
            else:
                os.kill(pid, 9)
        except Exception:
            pass

    async def _teardown_locked(self) -> None:
        self._cancel_idle_timer()
        login_page = self._login_page
        self._login_page = None
        chat_page = self._chat_page
        self._chat_page = None
        ctx = self._context
        self._context = None
        pw_mgr = self._pw_manager
        self._pw_manager = None
        self._playwright = None
        self.runs_since_start = 0

        for page in (login_page, chat_page):
            if page is not None:
                try:
                    await page.close()
                except Exception:
                    pass
        if ctx is not None:
            try:
                await ctx.close()
            except Exception as exc:
                logger.debug("Error closing SharedBrowserManager context: %s", exc)
        if pw_mgr is not None:
            try:
                await pw_mgr.__aexit__(None, None, None)
            except Exception as exc:
                logger.debug("Error exiting Patchright manager: %s", exc)
        self._reap_browser_pid()

    def _should_recycle_locked(self) -> str:
        if self._context is None:
            return ""
        # 1. Check browser connection health
        browser = getattr(self._context, "browser", None)
        if browser is not None:
            is_conn = getattr(browser, "is_connected", None)
            if callable(is_conn):
                try:
                    if not is_conn():
                        return "browser_disconnected"
                except Exception:
                    return "browser_disconnected"

        # 2. Scheduled daily quiet-hour recycle (once per calendar day)
        now_dt = self._now_dt_fn()
        today_str = now_dt.strftime("%Y-%m-%d")
        if (
            now_dt.hour == self.config.dm_daily_recycle_hour
            and self._last_daily_recycle_date != today_str
            and self.last_recycle_at > 0
            and (self._clock() - self.last_recycle_at) > 3600
        ):
            self._last_daily_recycle_date = today_str
            return f"daily_quiet_hour({self.config.dm_daily_recycle_hour:02d}:00)"

        # 3. RSS memory cap protection
        rss_mb = self._estimate_rss_mb()
        if rss_mb > 0 and rss_mb >= self.config.dm_max_rss_mb:
            return f"rss_limit({rss_mb:.0f}MB>={self.config.dm_max_rss_mb}MB)"

        # 4. Run-count recycle when not pinned to an active DM loop
        if (
            not self._dm_pinned
            and self.runs_since_start >= self.config.browser_max_runs_before_restart
        ):
            return f"run_limit({self.runs_since_start})"

        return ""

    async def _ensure_context_locked(self) -> Any:
        if self.is_shutting_down:
            raise BrowserUnavailableError("SharedBrowserManager is shutting down.")
        if not self.config.browser_enabled:
            raise BrowserUnavailableError("Browser backend is disabled in config.")

        recycle_reason = self._should_recycle_locked()
        if recycle_reason:
            logger.info("Recycling SharedBrowserManager (%s).", recycle_reason)
            await self._teardown_locked()

        if self._context is not None:
            return self._context

        factory = self._playwright_factory or _import_patchright_async()
        profile_dir = self._resolve_user_data_dir()

        pw_mgr = factory()
        try:
            pw = await pw_mgr.__aenter__()
            launch_kwargs: dict[str, Any] = {
                "user_data_dir": str(profile_dir),
                "channel": self.config.browser_channel or "msedge",
                "headless": bool(self.config.browser_headless),
                "locale": "zh-CN",
                "viewport": {"width": 1440, "height": 900},
                "args": [
                    "--disable-blink-features=AutomationControlled",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-infobars",
                    "--mute-audio",
                ],
            }
            ctx = await pw.chromium.launch_persistent_context(**launch_kwargs)
        except BrowserUnavailableError:
            try:
                await pw_mgr.__aexit__(None, None, None)
            except Exception:
                pass
            raise
        except Exception as exc:
            try:
                await pw_mgr.__aexit__(None, None, None)
            except Exception:
                pass
            raise BrowserUnavailableError(
                f"Failed to launch shared Patchright ({self.config.browser_channel}): {exc}"
            ) from exc

        self._pw_manager = pw_mgr
        self._playwright = pw
        self._context = ctx
        self.runs_since_start = 0
        self.last_recycle_at = self._clock()
        self._last_daily_recycle_date = self._now_dt_fn().strftime("%Y-%m-%d")

        # Record browser PID if exposed by Playwright/Patchright internals for clean reap.
        proc = getattr(getattr(ctx, "browser", None), "_impl_obj", None)
        pid = getattr(getattr(proc, "_process", None), "pid", None)
        self._browser_pid = int(pid) if isinstance(pid, int) and pid > 0 else None
        return ctx

    # ------------------------------------------------------------------
    # Tab Context Managers (Tab 0 persistent /chat, Tab 1 ephemeral)
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def temp_tab(
        self,
        *,
        viewport: dict[str, int] | None = None,
    ) -> AsyncIterator[Any]:
        """Acquire shared lock, open an ephemeral Tab 1, and ALWAYS close it in finally."""
        async with self.lock:
            self._cancel_idle_timer()
            ctx = await self._ensure_context_locked()
            self.runs_since_start += 1
            page = await ctx.new_page()
            try:
                if viewport and hasattr(page, "set_viewport_size"):
                    await page.set_viewport_size(viewport)
                yield page
            finally:
                try:
                    await page.close()
                except Exception:
                    pass
                self._schedule_idle_close()

    async def _ensure_chat_page_locked(self, *, ensure_url: bool = True) -> Any:
        ctx = await self._ensure_context_locked()
        page = self._chat_page
        page_closed = False
        if page is not None:
            is_closed_fn = getattr(page, "is_closed", None)
            if callable(is_closed_fn):
                try:
                    page_closed = bool(is_closed_fn())
                except Exception:
                    page_closed = True
        if page is None or page_closed:
            existing_pages = list(getattr(ctx, "pages", ()) or ())
            reuse = None
            for p in existing_pages:
                if p is self._login_page:
                    continue
                url = str(getattr(p, "url", "") or "")
                if "/chat" in url or url in ("", "about:blank"):
                    reuse = p
                    break
            page = reuse if reuse is not None else await ctx.new_page()
            if hasattr(page, "set_viewport_size"):
                try:
                    await page.set_viewport_size({"width": 1440, "height": 900})
                except Exception:
                    pass
            self._chat_page = page

        if ensure_url:
            cur_url = str(getattr(page, "url", "") or "")
            if "/chat" not in cur_url:
                await page.goto(
                    DOUYIN_CHAT_URL,
                    wait_until="domcontentloaded",
                    timeout=int(self.config.browser_nav_timeout_s * 1000),
                )
        return page

    @asynccontextmanager
    async def chat_tab(self, *, ensure_url: bool = True) -> AsyncIterator[Any]:
        """Acquire shared lock and yield persistent Tab 0 pinned to Douyin /chat."""
        async with self.lock:
            self._cancel_idle_timer()
            page = await self._ensure_chat_page_locked(ensure_url=ensure_url)
            try:
                yield page
            finally:
                self._schedule_idle_close()

    # ------------------------------------------------------------------
    # Login, QR Capture & Cookie Import Helpers (#43 §4)
    # ------------------------------------------------------------------

    def _profile_dir_path(self) -> Path:
        configured = (self.config.browser_user_data_dir or "").strip()
        if configured:
            return Path(configured)
        return Path(tempfile.gettempdir()) / "astrbot_douyin_watch_edge_profile"

    def _has_persisted_profile(self) -> bool:
        """Return True if isolated user_data_dir already contains a persisted browser profile."""
        profile_dir = self._profile_dir_path()
        if not profile_dir.is_dir():
            return False
        if (profile_dir / "Default").is_dir() or (profile_dir / "Local State").is_file():
            return True
        try:
            return any(profile_dir.iterdir())
        except OSError:
            return False

    async def _check_login_cookies_locked(self) -> bool:
        if self._context is None:
            self.is_logged_in = False
            return False
        try:
            cookies = await self._context.cookies(DOUYIN_HOME_URL)
        except Exception:
            cookies = []
        logged_in = _has_valid_sessionid(cookies)
        self.is_logged_in = logged_in
        return logged_in

    async def check_login_session(self, *, launch_if_needed: bool = False) -> bool:
        """Check whether the persistent Edge context holds a non-empty `sessionid` cookie.

        When `launch_if_needed=True` and the context is not yet open, launches the
        persistent context ONLY if `user_data_dir` already holds a persisted browser
        profile (avoiding unprompted Edge launches on fresh unlogged installs).
        """
        async with self.lock:
            if self._context is None:
                if (
                    not launch_if_needed
                    or not self.config.browser_enabled
                    or self.is_shutting_down
                    or self.captcha_tripped
                    or not self._has_persisted_profile()
                ):
                    self.is_logged_in = False
                    return False
                try:
                    await self._ensure_context_locked()
                except Exception as exc:
                    logger.debug(
                        "Cold-start login session check could not launch browser: %s",
                        exc,
                    )
                    self.is_logged_in = False
                    return False
                logged_in = await self._check_login_cookies_locked()
                if not logged_in:
                    self._schedule_idle_close()
                return logged_in
            return await self._check_login_cookies_locked()

    async def _page_has_captcha(self, page: Any) -> str | None:
        cur_url = str(getattr(page, "url", "") or "").lower()
        for hint in _CAPTCHA_URL_HINTS:
            if hint in cur_url:
                return f"Captcha URL detected ({hint})"
        locator_fn = getattr(page, "locator", None)
        if callable(locator_fn):
            for sel in CAPTCHA_DOM_SELECTORS:
                try:
                    loc = locator_fn(sel)
                    if await loc.count() > 0:
                        first = loc.first if hasattr(loc, "first") else loc
                        is_vis = getattr(first, "is_visible", None)
                        if not callable(is_vis) or await is_vis():
                            return f"Captcha/verification element visible ({sel})"
                except Exception:
                    continue
        return None

    async def _read_self_user_info(self, page: Any) -> tuple[str, str]:
        try:
            info = await page.evaluate(
                """() => {
                    const u = window.userInfoStore && window.userInfoStore.curLoginUserInfo;
                    if (!u) return {uid: '', nickname: ''};
                    return {
                        uid: String(u.uid || u.userId || u.id || ''),
                        nickname: String(u.nickname || u.nickName || ''),
                    };
                }"""
            )
            if isinstance(info, Mapping):
                uid = str(info.get("uid") or "").strip()
                nick = str(info.get("nickname") or "").strip()
                if uid:
                    self.self_uid = uid
                if nick:
                    self.self_nickname = nick
                return self.self_uid, self.self_nickname
        except Exception:
            pass
        return self.self_uid, self.self_nickname

    async def capture_login_qr(self, out_png_path: str | Path) -> DmLoginResult:
        """Navigate to douyin.com (`wait_until='commit'`), abort on captcha, screenshot QR."""
        target_png = Path(out_png_path)
        target_png.parent.mkdir(parents=True, exist_ok=True)

        async with self.lock:
            self._cancel_idle_timer()
            ctx = await self._ensure_context_locked()

            if await self._check_login_cookies_locked():
                page = await self._ensure_chat_page_locked(ensure_url=True)
                uid, nick = await self._read_self_user_info(page)
                self._dm_pinned = True
                return DmLoginResult(
                    ok=True,
                    self_uid=uid,
                    self_nickname=nick,
                    reason="already_logged_in",
                )

            if self._login_page is not None:
                try:
                    await self._login_page.close()
                except Exception:
                    pass
                self._login_page = None

            page = await ctx.new_page()
            self._login_page = page
            await page.goto(DOUYIN_HOME_URL, wait_until="commit", timeout=60_000)

            deadline = time.monotonic() + 15.0
            captured = False
            while time.monotonic() < deadline:
                captcha_hit = await self._page_has_captcha(page)
                if captcha_hit:
                    self.mark_captcha(captcha_hit)
                    raise CaptchaError(captcha_hit)

                if await self._check_login_cookies_locked():
                    uid, nick = await self._read_self_user_info(page)
                    return DmLoginResult(
                        ok=True,
                        self_uid=uid,
                        self_nickname=nick,
                        reason="already_logged_in",
                    )

                locator_fn = getattr(page, "locator", None)
                if callable(locator_fn):
                    for sel in QR_CONTAINER_SELECTORS:
                        try:
                            loc = locator_fn(sel)
                            if await loc.count() > 0:
                                target = loc.first if hasattr(loc, "first") else loc
                                is_vis = getattr(target, "is_visible", None)
                                if not callable(is_vis) or await is_vis():
                                    await target.screenshot(path=str(target_png))
                                    if target_png.is_file() and target_png.stat().st_size > 0:
                                        captured = True
                                        break
                        except Exception:
                            continue
                if captured:
                    break
                await asyncio.sleep(0.5)

            if not captured:
                # Fallback: capture full viewport so admin still receives the login modal.
                await page.screenshot(path=str(target_png))
                captured = target_png.is_file() and target_png.stat().st_size > 0

            if not captured:
                return DmLoginResult(ok=False, reason="qr_capture_failed")

            return DmLoginResult(
                ok=True,
                reason="qr_captured",
                qr_path=str(target_png),
            )

    async def wait_for_login_session(
        self,
        *,
        timeout_s: int | None = None,
        poll_interval_s: float = 2.0,
    ) -> DmLoginResult:
        """Poll `context.cookies` for non-empty `sessionid`, dismiss trust prompt, open `/chat`."""
        limit_s = (
            self.config.dm_login_timeout_s if timeout_s is None else max(1, int(timeout_s))
        )
        deadline = time.monotonic() + float(limit_s)

        while time.monotonic() < deadline:
            async with self.lock:
                if self._context is None:
                    return DmLoginResult(ok=False, reason="browser_closed")
                if self._login_page is not None:
                    captcha_hit = await self._page_has_captcha(self._login_page)
                    if captcha_hit:
                        self.mark_captcha(captcha_hit)
                        raise CaptchaError(captcha_hit)

                if await self._check_login_cookies_locked():
                    # Dismiss optional "保存登录信息" dialog if shown.
                    if self._login_page is not None:
                        try:
                            btn = self._login_page.locator(TRUST_LOGIN_CANCEL_SEL)
                            if await btn.count() > 0:
                                first = btn.first if hasattr(btn, "first") else btn
                                await first.click(timeout=3000)
                        except Exception:
                            pass
                        try:
                            await self._login_page.close()
                        except Exception:
                            pass
                        self._login_page = None

                    chat_page = await self._ensure_chat_page_locked(ensure_url=True)
                    uid, nick = await self._read_self_user_info(chat_page)
                    self.clear_captcha()
                    self._dm_pinned = True
                    return DmLoginResult(
                        ok=True,
                        self_uid=uid,
                        self_nickname=nick,
                        reason="logged_in",
                    )

            await asyncio.sleep(max(0.05, float(poll_interval_s)))

        async with self.lock:
            if self._login_page is not None:
                try:
                    await self._login_page.close()
                except Exception:
                    pass
                self._login_page = None
        return DmLoginResult(ok=False, reason="login_timeout")

    async def import_cookies(self, raw_cookie_str: str) -> DmLoginResult:
        """Import DevTools JSON array or `k=v;` cookie string and verify `sessionid`."""
        cookies = parse_cookies(raw_cookie_str)
        if not cookies:
            return DmLoginResult(ok=False, reason="no_valid_cookies_parsed")

        async with self.lock:
            self._cancel_idle_timer()
            ctx = await self._ensure_context_locked()
            await ctx.add_cookies(cookies)
            if not await self._check_login_cookies_locked():
                return DmLoginResult(
                    ok=False,
                    reason="missing_non_empty_sessionid_cookie",
                )
            chat_page = await self._ensure_chat_page_locked(ensure_url=True)
            uid, nick = await self._read_self_user_info(chat_page)
            self.clear_captcha()
            self._dm_pinned = True
            return DmLoginResult(
                ok=True,
                self_uid=uid,
                self_nickname=nick,
                reason="cookies_imported",
            )

    # ------------------------------------------------------------------
    # Lifecycle & Health
    # ------------------------------------------------------------------

    async def recycle(self) -> None:
        """Force a clean browser restart while preserving persistent `user_data_dir`."""
        async with self.lock:
            await self._teardown_locked()
            if self._dm_pinned and not self.is_shutting_down:
                await self._ensure_chat_page_locked(ensure_url=True)

    async def close(self) -> None:
        """Shut down the shared browser cleanly and reap any child processes."""
        self.is_shutting_down = True
        self._dm_pinned = False
        async with self.lock:
            await self._teardown_locked()

    async def health_check(self) -> HealthStatus:
        started = time.perf_counter()
        if not self.config.browser_enabled:
            return HealthStatus(
                ok=False,
                component="shared_browser",
                message="Disabled by config (browser_enabled=False)",
            )
        try:
            async with self.temp_tab() as page:
                await page.goto("about:blank", timeout=5000)
            latency_ms = (time.perf_counter() - started) * 1000.0
            return HealthStatus(
                ok=True,
                component="shared_browser",
                message=(
                    f"OK (Patchright + {self.config.browser_channel}, "
                    f"headless={self.config.browser_headless}, logged_in={self.is_logged_in})"
                ),
                latency_ms=round(latency_ms, 1),
                details=self.status_snapshot(),
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            return HealthStatus(
                ok=False,
                component="shared_browser",
                message=str(exc),
                latency_ms=round(latency_ms, 1),
            )

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "channel": self.config.browser_channel,
            "headless": self.config.browser_headless,
            "context_open": self._context is not None,
            "chat_tab_open": self._chat_page is not None,
            "dm_pinned": self._dm_pinned,
            "is_logged_in": self.is_logged_in,
            "captcha_tripped": self.captcha_tripped,
            "captcha_reason": self.captcha_reason,
            "is_shutting_down": self.is_shutting_down,
            "runs_since_start": self.runs_since_start,
            "last_recycle_at": self.last_recycle_at,
            "rss_mb": round(self._estimate_rss_mb(), 1),
        }

    async def __aenter__(self) -> SharedBrowserManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()
