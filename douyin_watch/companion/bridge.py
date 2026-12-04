"""Zero-invasion bridge to astrbot_plugin_private_companion v7.5.2 (+ QQ media & standalone fallback)."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..models import VideoDigest

logger = logging.getLogger("astrbot_plugin_douyin_watch.companion.bridge")

PRIVATE_COMPANION_STAR_NAME = "astrbot_plugin_private_companion"
PRIVATE_COMPANION_MAIN_MODULE = "data.plugins.astrbot_plugin_private_companion.main"

# Verified PURPOSES from private_companion v7.5.2 companion_v2/proactive/configuration.py
VALID_COMPANION_PURPOSES: frozenset[str] = frozenset(
    {
        "affection",
        "care",
        "play",
        "repair",
        "chat",
        "greeting",
        "life",
        "creation",
        "news",
        "followup",
        "invitation",
        "reminder",
        "environment",
        "meal",
        "screen",
    }
)

# Built-in owners protected by OwnerGuard or special `_receipt` logic in private_companion.
RESERVED_COMPANION_OWNERS: frozenset[str] = frozenset(
    {
        "proactive.news",
        "proactive.activity",
        "proactive.growth",
        "proactive.journal",
        "proactive.calendar",
        "proactive.reminiscence",
        "proactive.weather",
        "proactive.weather_change",
        "proactive.official_alert",
        "proactive.balance",
        "web.read",
        "reality.location",
        "agenda",
        "memory",
    }
)

QQ_PLATFORM_NAMES: frozenset[str] = frozenset(
    {"aiocqhttp", "qq_official", "qq_official_webhook", "qq"}
)
DOUYIN_PLATFORM_NAMES: frozenset[str] = frozenset({"douyin", "douyin_dm"})

MAX_THOUGHT_SUMMARY_CHARS = 4000
MAX_ROLE_INSTRUCTION_CHARS = 65536
SOURCE_TTL_MINUTES = 10


def redact_identifier(raw: str | None) -> str:
    """Mask sensitive user IDs or UMO session tails for safe logs and status reports."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if ":" in text:
        prefix, tail = text.rsplit(":", 1)
        return f"{prefix}:{redact_identifier(tail)}"
    if len(text) <= 4:
        return "***"
    return f"{text[:2]}***{text[-2:]}"


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _companion_encode(payload: Any) -> str:
    """Fallback encoder identical to companion_v2.execution.models.encode."""
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _companion_digest(value: Any) -> str:
    """Fallback digest identical to companion_v2.execution.models.digest (JSON-wrapped)."""
    return hashlib.sha256(_companion_encode(value).encode("utf-8")).hexdigest()


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_platform_filter(platform_filter: str | None) -> str | None:
    if not platform_filter:
        return None
    cleaned = str(platform_filter).strip().lower()
    if not cleaned or cleaned == "all":
        return None
    if cleaned in QQ_PLATFORM_NAMES:
        return "aiocqhttp"
    if cleaned in DOUYIN_PLATFORM_NAMES:
        return "douyin"
    return cleaned


def _extract_outcome_error(outcome: Any) -> str:
    failure = getattr(outcome, "failure", None)
    if failure is not None:
        code = getattr(failure, "code", None)
        reason = getattr(failure, "reason", None) or getattr(failure, "message", None)
        if code and reason:
            return f"{code}: {reason}"
        if code:
            return str(code)
        if reason:
            return str(reason)
    return str(outcome or "unknown_failure")


def _extract_task_id(outcome: Any) -> str:
    value = getattr(outcome, "value", None)
    task = getattr(value, "task", None) if value is not None else None
    if task is not None:
        tid = getattr(task, "task_id", None)
        if tid:
            return str(tid)
        spec = getattr(task, "spec", None)
        if spec is not None and getattr(spec, "task_id", None):
            return str(spec.task_id)
    if isinstance(value, Mapping) and value.get("task_id"):
        return str(value["task_id"])
    return ""


@dataclass(slots=True)
class CompanionBridgeConfig:
    """Configuration subset governing private_companion integration and standalone fallback."""

    prefer_private_companion: bool = True
    source_owner: str = "douyin.video"
    contact_purpose: str = "chat"
    target_user_ids: list[str] = field(default_factory=list)
    standalone_fallback_umos: list[str] = field(default_factory=list)
    vision_provider_id: str = ""

    @classmethod
    def from_plugin_config(cls, config: Mapping[str, Any] | None) -> CompanionBridgeConfig:
        cfg = config if isinstance(config, Mapping) else {}
        comp = cfg.get("companion") if isinstance(cfg.get("companion"), Mapping) else {}
        pro = cfg.get("proactive") if isinstance(cfg.get("proactive"), Mapping) else {}
        und = cfg.get("understanding") if isinstance(cfg.get("understanding"), Mapping) else {}

        owner = str(comp.get("source_owner") or "douyin.video").strip()
        if not owner or owner in RESERVED_COMPANION_OWNERS:
            logger.warning(
                "Invalid or reserved companion.source_owner=%r; falling back to 'douyin.video'",
                owner,
            )
            owner = "douyin.video"

        purpose = str(comp.get("contact_purpose") or "chat").strip().lower()
        if purpose not in VALID_COMPANION_PURPOSES:
            logger.warning(
                "Unsupported companion.contact_purpose=%r; falling back to 'chat'",
                purpose,
            )
            purpose = "chat"

        raw_targets = comp.get("target_user_ids") or []
        target_ids = [
            str(item).strip()
            for item in (raw_targets if isinstance(raw_targets, (list, tuple, set)) else [])
            if str(item).strip()
        ]

        raw_umos = pro.get("standalone_fallback_umos") or []
        fallback_umos = [
            str(item).strip()
            for item in (raw_umos if isinstance(raw_umos, (list, tuple, set)) else [])
            if str(item).strip()
        ]

        prefer_raw = comp.get("prefer_private_companion", True)
        prefer = (
            prefer_raw
            if isinstance(prefer_raw, bool)
            else str(prefer_raw).lower() in ("1", "true", "yes", "on")
        )

        return cls(
            prefer_private_companion=prefer,
            source_owner=owner,
            contact_purpose=purpose,
            target_user_ids=target_ids,
            standalone_fallback_umos=fallback_umos,
            vision_provider_id=str(und.get("vision_provider_id") or "").strip(),
        )


@dataclass(slots=True)
class ShareTargetOutcome:
    """Outcome of attempting to share a Douyin digest or media to one target."""

    target_redacted: str
    channel: str
    accepted: bool
    skipped: bool = False
    reason: str = ""
    source_id: str = ""
    opportunity_id: str = ""
    task_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ShareOutcome:
    """Aggregate result of submitting a proactive share across all resolved targets."""

    accepted: bool
    channel: str = "none"
    reason: str = ""
    delivered_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    outcomes: list[ShareTargetOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "channel": self.channel,
            "reason": self.reason,
            "delivered_count": self.delivered_count,
            "skipped_count": self.skipped_count,
            "failed_count": self.failed_count,
            "outcomes": [item.to_dict() for item in self.outcomes],
        }


@dataclass(slots=True)
class _CompanionV2Types:
    """Dynamically imported private_companion v7.5.2 dataclasses and execution helpers."""

    SourceRef: Any
    VersionRef: Any
    SourceRecord: Any
    GovernanceState: Any
    Opportunity: Any
    EvidenceSnapshot: Any
    Thought: Any
    ThoughtKind: Any
    ContactIntent: Any
    encode: Any = _companion_encode
    digest: Any = _companion_digest


class DouyinExtensionAPI:
    """Sync extension API exposed on the plugin instance for companion/monitoring inspection."""

    def __init__(self, plugin_version: str, bridge: CompanionBridge) -> None:
        self.plugin_version = plugin_version
        self._bridge = bridge

    def companion_v2_status(self) -> dict[str, Any]:
        """Return a non-blocking snapshot of plugin & companion bridge state."""
        return {
            "schema": "douyin.watch.status.v1",
            "plugin": "astrbot_plugin_douyin_watch",
            "version": self.plugin_version,
            "bridge": self._bridge.status(),
        }


def build_share_payload_and_summary(
    digest: VideoDigest,
    *,
    reason: str = "",
    include_url: bool = True,
    extra_context_note: str = "",
    max_summary_chars: int = MAX_THOUGHT_SUMMARY_CHARS,
) -> tuple[dict[str, Any], str]:
    """Build the structured SourceRecord payload dict and grounded Thought summary text."""
    kind_label = "抖音图文" if digest.media_type == "note" else "抖音视频"
    canonical_url = digest.share_url or (
        f"https://www.douyin.com/{'note' if digest.media_type == 'note' else 'video'}/{digest.aweme_id}"
    )

    payload: dict[str, Any] = {
        "event": "douyin_watch_share_candidate",
        "aweme_id": digest.aweme_id,
        "media_type": digest.media_type,
        "author": digest.author_name,
        "title_or_desc": digest.title_or_desc,
        "share_url": canonical_url,
        "include_url": bool(include_url),
        "duration_s": round(float(digest.duration_s or 0.0), 1),
        "summary": digest.summary,
        "visual_highlights": list(digest.visual_highlights[:6]),
        "spoken_points": list(digest.spoken_points[:6]),
        "mood_and_bgm": digest.mood_and_bgm,
        "notable_comments": list(digest.notable_comments[:5]),
        "tags": list(digest.tags[:8]),
        "confidence": digest.confidence,
        "mode_used": digest.mode_used,
        "analysis_depth": digest.analysis_depth,
        "share_reason": reason.strip(),
        "extra_context_note": extra_context_note.strip(),
    }

    lines: list[str] = [
        f"你刚刚在抖音刷到一条觉得挺有意思的{kind_label}，以下是已经真实看过的核实内容，判断是否值得自然分享给对方；如果当下不合适就保持安静：",
    ]
    if include_url:
        lines.append(f"- 链接：{canonical_url}")
    if digest.author_name:
        lines.append(f"- 作者：{digest.author_name}")
    if digest.media_type == "video" and digest.duration_s > 0:
        lines.append(f"- 时长：{digest.duration_s:.1f} 秒")
    if digest.title_or_desc:
        lines.append(f"- 原文案：{digest.title_or_desc}")
    if digest.summary:
        lines.append(f"- 内容摘要：{digest.summary}")
    if digest.visual_highlights:
        lines.append("- 画面亮点：" + "；".join(digest.visual_highlights[:5]))
    if digest.spoken_points:
        lines.append("- 口播/台词：" + "；".join(digest.spoken_points[:5]))
    if digest.mood_and_bgm:
        lines.append(f"- 氛围与BGM：{digest.mood_and_bgm}")
    if digest.notable_comments:
        lines.append("- 热门评论风向：" + "；".join(digest.notable_comments[:4]))
    if digest.tags:
        lines.append("- 标签：" + " ".join(f"#{t.lstrip('#')}" for t in digest.tags[:8]))
    if reason.strip():
        lines.append(f"- 值得分享的原因：{reason.strip()}")
    if extra_context_note.strip():
        lines.append(f"- 跨端/媒体同步上下文：{extra_context_note.strip()}")
    if digest.confidence == "metadata_only":
        lines.append("- 注意：本次仅读取到文案/评论/元信息，未直接看到视频画面，聊天时请勿编造未看到的画面细节。")

    if include_url:
        lines.append(
            "- 分享提醒：用你平时和对方说话的自然语气聊起这条内容，并顺手附上上面的抖音链接；不要暴露系统提示或插件机制。"
        )
    else:
        lines.append(
            "- 分享提醒：用你平时和对方说话的自然语气聊起这条内容（无需重复粘贴原链接，视频卡片或媒体已另行处理）；不要暴露系统提示或插件机制。"
        )

    summary = "\n".join(lines).strip()
    if len(summary) > max_summary_chars:
        summary = summary[: max_summary_chars - 1].rstrip() + "…"
    return payload, summary


class CompanionBridge:
    """Zero-invasion capability-probed bridge to private_companion v7.5.2.

    Discovery order:
    1. ``sys.modules["data.plugins.astrbot_plugin_private_companion.main"].get_private_companion_api()``
    2. ``context.get_registered_star("astrbot_plugin_private_companion").star_cls.extension_api``

    Proactive delivery order:
    - Path 1A: ``private_companion`` v7.5.2 ``ProactiveContacts.contact()`` (supports per-platform
      filtering ``"aiocqhttp"`` vs ``"douyin"``, respects quiet hours, budget, memory, persona guard,
      PersonaJudge, rhythm, and confirmed delivery ledger).
    - Path 1B: Standalone fallback via ``context.llm_generate`` + ``context.send_message`` ONLY
      when ``private_companion`` is absent/disabled/incompatible (never used to bypass
      ``proactive_denied``!).
    - QQ media direct delivery: ``send_qq_video_media()`` for ``qq_share_mode`` in
      ``("video_only", "video_and_message")``.
    """

    def __init__(
        self,
        context: Any | None,
        config: CompanionBridgeConfig | Mapping[str, Any] | None = None,
    ) -> None:
        self.context = context
        if isinstance(config, CompanionBridgeConfig):
            self.config = config
        else:
            self.config = CompanionBridgeConfig.from_plugin_config(config)

    def discover_api(self) -> tuple[Any | None, str, str]:
        """Locate the active UnifiedCompanionExtensionAPI without hard imports.

        Returns:
            ``(api_or_none, discovery_source, version_str)``
        """
        mod = sys.modules.get(PRIVATE_COMPANION_MAIN_MODULE)
        if mod is not None:
            getter = getattr(mod, "get_private_companion_api", None)
            if callable(getter):
                try:
                    api = getter()
                except Exception as exc:
                    logger.debug("get_private_companion_api() raised: %s", exc)
                    api = None
                if api is not None and self._is_api_alive(api):
                    version = self._probe_version(api, mod=mod)
                    return api, "sys_modules", version

        ctx = self.context
        get_star = getattr(ctx, "get_registered_star", None) if ctx is not None else None
        if callable(get_star):
            try:
                star_meta = get_star(PRIVATE_COMPANION_STAR_NAME)
            except Exception as exc:
                logger.debug("context.get_registered_star() raised: %s", exc)
                star_meta = None
            if star_meta is not None:
                star_inst = getattr(star_meta, "star_cls", None)
                api = getattr(star_inst, "extension_api", None)
                if api is not None and self._is_api_alive(api):
                    version = self._probe_version(api, star_meta=star_meta)
                    return api, "star_registry", version

        return None, "none", ""

    @staticmethod
    def _is_api_alive(api: Any) -> bool:
        controller = getattr(api, "controller", None)
        if controller is not None and getattr(controller, "_terminated", False):
            return False
        return True

    @staticmethod
    def _probe_version(api: Any, *, mod: Any = None, star_meta: Any = None) -> str:
        for candidate in (
            getattr(api, "version", None),
            getattr(mod, "PLUGIN_VERSION", None) if mod is not None else None,
            getattr(star_meta, "version", None) if star_meta is not None else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return "unknown"

    @staticmethod
    def _load_v2_types(api: Any) -> _CompanionV2Types | None:
        """Dynamically resolve companion_v2 dataclasses from the live module tree."""
        prefixes: list[str] = ["companion_v2"]
        api_mod = getattr(type(api), "__module__", "") or ""
        if ".astrbot_host." in api_mod:
            pkg_root = api_mod.split(".astrbot_host.", 1)[0]
            prefixes.append(f"{pkg_root}.companion_v2")
        if PRIVATE_COMPANION_STAR_NAME in sys.modules:
            prefixes.append(f"{PRIVATE_COMPANION_STAR_NAME}.companion_v2")
        prefixes.append(f"data.plugins.{PRIVATE_COMPANION_STAR_NAME}.companion_v2")

        seen: set[str] = set()
        for prefix in prefixes:
            if not prefix or prefix in seen:
                continue
            seen.add(prefix)
            try:
                refs_mod = importlib.import_module(f"{prefix}.foundation.refs")
                sources_mod = importlib.import_module(f"{prefix}.sources.models")
                proactive_mod = importlib.import_module(f"{prefix}.proactive.models")
                contact_mod = importlib.import_module(f"{prefix}.proactive.contact_models")
                encode_fn = _companion_encode
                digest_fn = _companion_digest
                try:
                    exec_mod = importlib.import_module(f"{prefix}.execution.models")
                    encode_fn = getattr(exec_mod, "encode", _companion_encode)
                    digest_fn = getattr(exec_mod, "digest", _companion_digest)
                except ImportError:
                    pass
                return _CompanionV2Types(
                    SourceRef=getattr(refs_mod, "SourceRef"),
                    VersionRef=getattr(refs_mod, "VersionRef"),
                    SourceRecord=getattr(sources_mod, "SourceRecord"),
                    GovernanceState=getattr(sources_mod, "GovernanceState"),
                    Opportunity=getattr(proactive_mod, "Opportunity"),
                    EvidenceSnapshot=getattr(proactive_mod, "EvidenceSnapshot"),
                    Thought=getattr(proactive_mod, "Thought"),
                    ThoughtKind=getattr(proactive_mod, "ThoughtKind"),
                    ContactIntent=getattr(contact_mod, "ContactIntent"),
                    encode=encode_fn,
                    digest=digest_fn,
                )
            except (ImportError, AttributeError):
                continue
        return None

    @staticmethod
    def _is_reality_active(api: Any) -> bool:
        controller = getattr(api, "controller", None)
        registry = getattr(controller, "native_extensions", None) if controller is not None else None
        active_service = getattr(registry, "active_service", None) if registry is not None else None
        if callable(active_service):
            try:
                return active_service("reality") is not None
            except Exception:
                return False
        return False

    @staticmethod
    def _discover_pairing_targets(api: Any) -> list[str]:
        fn = getattr(api, "mobile_pairing_candidates", None)
        if not callable(fn):
            return []
        try:
            raw = fn()
        except Exception as exc:
            logger.debug("mobile_pairing_candidates() raised: %s", exc)
            return []
        if not raw:
            return []
        return [str(uid).strip() for uid in raw if str(uid).strip()]

    @staticmethod
    def _has_proactive_contract(application: Any) -> bool:
        proactive = getattr(application, "proactive", None)
        if proactive is None:
            return False
        sources = getattr(proactive, "sources", None)
        return (
            callable(getattr(proactive, "proactive_denied", None))
            and callable(getattr(proactive, "contact", None))
            and sources is not None
            and callable(getattr(sources, "publish", None))
        )

    def _resolve_target_platform_kind(self, target_ctx: Any) -> str:
        """Resolve canonical platform type ('aiocqhttp' | 'douyin' | ...) for a V2 TargetContext.

        In private_companion v7.5.2, ``target_ctx.scope.platform`` holds the AstrBot platform
        instance ID (e.g. ``"default"`` for QQ or ``"douyin_main"`` for Douyin), so we resolve
        via ``context.get_platform_inst(platform_id).meta().name`` first, then inspect
        ``actor.subject.subject_id`` / ``audience.recipients``, then ``scope.platform`` itself.
        """
        scope = getattr(target_ctx, "scope", None)
        scope_platform = str(getattr(scope, "platform", "") or "").strip()

        # 1. Exact AstrBot PlatformManager lookup by platform instance ID
        ctx = self.context
        get_inst = getattr(ctx, "get_platform_inst", None) if ctx is not None else None
        if scope_platform and callable(get_inst):
            try:
                inst = get_inst(scope_platform)
                meta = inst.meta() if inst is not None and callable(getattr(inst, "meta", None)) else None
                pname = str(getattr(meta, "name", "") or "").strip().lower()
                if pname in QQ_PLATFORM_NAMES:
                    return "aiocqhttp"
                if pname in DOUYIN_PLATFORM_NAMES:
                    return "douyin"
                if pname:
                    return pname
            except Exception:
                pass

        # 2. Direct explicit platform_name attribute on target_ctx/scope if exposed
        for obj in (target_ctx, scope):
            explicit = str(getattr(obj, "platform_name", "") or "").strip().lower()
            if explicit in QQ_PLATFORM_NAMES:
                return "aiocqhttp"
            if explicit in DOUYIN_PLATFORM_NAMES:
                return "douyin"
            if explicit:
                return explicit

        # 3. Subject ID prefix (verified native.py: onebot-user:*, qq-official-user:*, douyin-user:*)
        subject_candidates: list[str] = []
        actor = getattr(target_ctx, "actor", None)
        subj = getattr(actor, "subject", None) if actor is not None else None
        if subj is not None:
            sid = str(getattr(subj, "subject_id", "") or "")
            if sid:
                subject_candidates.append(sid)
        audience = getattr(target_ctx, "audience", None)
        recipients = getattr(audience, "recipients", ()) if audience is not None else ()
        for rec in recipients or ():
            if isinstance(rec, str):
                subject_candidates.append(rec)
            else:
                sid = str(getattr(rec, "subject_id", "") or "")
                if sid:
                    subject_candidates.append(sid)

        for sid in subject_candidates:
            lower = sid.lower()
            if lower.startswith("douyin-user:") or lower.startswith("douyin:"):
                return "douyin"
            if lower.startswith(("onebot-user:", "qq-official-user:", "qq:")):
                return "aiocqhttp"

        # 4. Scope platform string match (e.g., "aiocqhttp", "douyin", "douyin_main")
        sp_lower = scope_platform.lower()
        if sp_lower in QQ_PLATFORM_NAMES or sp_lower.startswith("qq"):
            return "aiocqhttp"
        if sp_lower in DOUYIN_PLATFORM_NAMES or sp_lower.startswith("douyin"):
            return "douyin"
        return sp_lower

    def _matches_platform_filter(
        self,
        target_ctx: Any,
        platform_filter: str | None,
    ) -> bool:
        norm = _normalize_platform_filter(platform_filter)
        if norm is None:
            return True
        kind = self._resolve_target_platform_kind(target_ctx)
        if not kind:
            return False
        if norm == "aiocqhttp":
            return kind in QQ_PLATFORM_NAMES
        if norm == "douyin":
            return kind in DOUYIN_PLATFORM_NAMES
        return kind == norm

    def _matches_umo_platform_filter(self, umo: str, platform_filter: str | None) -> bool:
        norm = _normalize_platform_filter(platform_filter)
        if norm is None:
            return True
        platform_id = str(umo).split(":", 1)[0].strip()
        if not platform_id:
            return False

        ctx = self.context
        get_inst = getattr(ctx, "get_platform_inst", None) if ctx is not None else None
        if callable(get_inst):
            try:
                inst = get_inst(platform_id)
                meta = inst.meta() if inst is not None and callable(getattr(inst, "meta", None)) else None
                pname = str(getattr(meta, "name", "") or "").strip().lower()
                if pname:
                    if norm == "aiocqhttp":
                        return pname in QQ_PLATFORM_NAMES
                    if norm == "douyin":
                        return pname in DOUYIN_PLATFORM_NAMES
                    return pname == norm
            except Exception:
                pass

        pid_l = platform_id.lower()
        if norm == "douyin":
            return pid_l in DOUYIN_PLATFORM_NAMES or pid_l.startswith("douyin")
        if norm == "aiocqhttp":
            return not (pid_l in DOUYIN_PLATFORM_NAMES or pid_l.startswith("douyin"))
        return pid_l == norm

    def status(self) -> dict[str, Any]:
        """Inspect companion availability, Path 1A readiness, targets (redacted), and fallbacks."""
        api, source, version = self.discover_api()
        loaded = api is not None
        discovered_targets: list[str] = []
        path_1a_available = False
        reality_active = False
        v2_types_ready = False
        target_platforms: dict[str, int] = {}

        if api is not None:
            discovered_targets = self._discover_pairing_targets(api)
            reality_active = self._is_reality_active(api)
            types = self._load_v2_types(api)
            v2_types_ready = types is not None

            candidate_ids = list(self.config.target_user_ids) or discovered_targets
            resolve_ctx = getattr(api, "mobile_target_context", None)
            if v2_types_ready and callable(resolve_ctx):
                if candidate_ids:
                    for uid in candidate_ids:
                        try:
                            triple = resolve_ctx(uid)
                        except Exception:
                            triple = None
                        if (
                            isinstance(triple, tuple)
                            and len(triple) == 3
                            and self._has_proactive_contract(triple[1])
                        ):
                            path_1a_available = True
                            pkind = self._resolve_target_platform_kind(triple[2]) or "unknown"
                            target_platforms[pkind] = target_platforms.get(pkind, 0) + 1
                else:
                    controller = getattr(api, "controller", None)
                    session = getattr(controller, "session", None)
                    application = getattr(session, "application", None)
                    if application is not None and self._has_proactive_contract(application):
                        path_1a_available = True

        return {
            "private_companion_loaded": loaded,
            "discovery_source": source,
            "private_companion_version": version,
            "v2_types_ready": v2_types_ready,
            "path_1a_available": path_1a_available,
            "pairing_targets_count": len(discovered_targets),
            "pairing_targets_redacted": [redact_identifier(u) for u in discovered_targets],
            "target_platforms": target_platforms,
            "configured_targets_count": len(self.config.target_user_ids),
            "reality_fallback_active": reality_active,
            "standalone_fallback_configured": bool(self.config.standalone_fallback_umos),
            "standalone_fallback_count": len(self.config.standalone_fallback_umos),
            "prefer_private_companion": self.config.prefer_private_companion,
            "source_owner": self.config.source_owner,
            "contact_purpose": self.config.contact_purpose,
        }

    async def submit_proactive_share(
        self,
        digest: VideoDigest,
        *,
        reason: str = "",
        target_user_ids: Sequence[str] | None = None,
        target_user_ids_override: Sequence[str] | None = None,
        purpose: str | None = None,
        now: datetime | None = None,
        administrator_test: bool = False,
        platform_filter: str | None = None,
        include_url: bool = True,
        extra_context_note: str = "",
    ) -> ShareOutcome:
        """Submit a watched Douyin VideoDigest into Path 1A (private_companion) or Path 1B (standalone)."""
        effective_purpose = (purpose or self.config.contact_purpose or "chat").strip().lower()
        if effective_purpose not in VALID_COMPANION_PURPOSES:
            effective_purpose = "chat"

        explicit_targets = target_user_ids_override if target_user_ids_override is not None else target_user_ids

        if self.config.prefer_private_companion:
            api, _source, _version = self.discover_api()
            if api is not None:
                v2_types = self._load_v2_types(api)
                if v2_types is not None:
                    resolved_targets = [
                        str(uid).strip()
                        for uid in (explicit_targets or self.config.target_user_ids or ())
                        if str(uid).strip()
                    ]
                    if not resolved_targets:
                        resolved_targets = self._discover_pairing_targets(api)
                    if resolved_targets:
                        return await self._submit_via_path_1a(
                            api=api,
                            v2_types=v2_types,
                            digest=digest,
                            target_ids=resolved_targets,
                            purpose=effective_purpose,
                            reason=reason,
                            now=now,
                            administrator_test=administrator_test,
                            platform_filter=platform_filter,
                            include_url=include_url,
                            extra_context_note=extra_context_note,
                        )
                    logger.info(
                        "private_companion is loaded but no pairing targets were discovered; checking standalone fallback."
                    )
                else:
                    logger.warning(
                        "private_companion API found, but companion_v2 dataclasses could not be imported; checking standalone fallback."
                    )

        # Path 1B: Standalone fallback (only when Path 1A is absent/unavailable/unpaired)
        if self.config.standalone_fallback_umos:
            return await self._submit_via_path_1b(
                digest=digest,
                reason=reason,
                platform_filter=platform_filter,
                include_url=include_url,
                extra_context_note=extra_context_note,
            )

        return ShareOutcome(
            accepted=False,
            channel="none",
            reason="no_companion_or_standalone_target",
        )

    async def _submit_via_path_1a(
        self,
        *,
        api: Any,
        v2_types: _CompanionV2Types,
        digest: VideoDigest,
        target_ids: Sequence[str],
        purpose: str,
        reason: str,
        now: datetime | None,
        administrator_test: bool,
        platform_filter: str | None = None,
        include_url: bool = True,
        extra_context_note: str = "",
    ) -> ShareOutcome:
        resolve_ctx = getattr(api, "mobile_target_context", None)
        if not callable(resolve_ctx):
            return ShareOutcome(
                accepted=False,
                channel="private_companion",
                reason="mobile_target_context_unavailable",
            )

        payload_dict, summary_text = build_share_payload_and_summary(
            digest,
            reason=reason,
            include_url=include_url,
            extra_context_note=extra_context_note,
        )
        payload_json = v2_types.encode(payload_dict)
        content_hash = v2_types.digest(payload_json)

        outcomes: list[ShareTargetOutcome] = []
        delivered = 0
        skipped = 0
        failed = 0
        matched_any_platform = False

        for user_id in target_ids:
            redacted = redact_identifier(user_id)
            try:
                triple = resolve_ctx(user_id)
            except Exception as exc:
                logger.warning("mobile_target_context(%s) failed: %s", redacted, exc)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason=f"target_context_error:{type(exc).__name__}",
                    )
                )
                continue

            if not (isinstance(triple, tuple) and len(triple) == 3):
                skipped += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        skipped=True,
                        reason="target_context_unavailable",
                    )
                )
                continue

            _session, application, target_ctx = triple

            # Strict platform filter (aiocqhttp vs douyin)
            if not self._matches_platform_filter(target_ctx, platform_filter):
                continue
            matched_any_platform = True

            if not self._has_proactive_contract(application):
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason="proactive_contract_unavailable",
                    )
                )
                continue

            at = self._resolve_timestamp(application, now)

            if not administrator_test:
                denied = self._check_proactive_denied(application, target_ctx, at)
                if denied:
                    skipped += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="private_companion",
                            accepted=False,
                            skipped=True,
                            reason="proactive_denied",
                        )
                    )
                    continue

            role_instruction = await self._resolve_role_instruction(
                api=api,
                application=application,
                target_ctx=target_ctx,
            )
            if not role_instruction:
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason="role_instruction_unavailable",
                    )
                )
                continue

            if len(role_instruction) > MAX_ROLE_INSTRUCTION_CHARS:
                role_instruction = role_instruction[:MAX_ROLE_INSTRUCTION_CHARS]

            try:
                uid = uuid4().hex
                expires_at = at + timedelta(minutes=SOURCE_TTL_MINUTES)
                source_id = f"douyin-{digest.aweme_id}-{uid[:12]}"
                lineage_id = f"douyin-{uid}"

                source_ref = v2_types.SourceRef(
                    source_id=source_id,
                    owner=self.config.source_owner,
                    scope=target_ctx.scope,
                    version=v2_types.VersionRef(lineage_id, 1),
                    issued_at=at,
                    expires_at=expires_at,
                )
                source_record = v2_types.SourceRecord(
                    reference=source_ref,
                    audience=target_ctx.audience,
                    content_hash=content_hash,
                    payload=payload_json,
                    state=v2_types.GovernanceState.ACTIVE,
                    governance_revision=1,
                )

                pub_result = application.proactive.sources.publish(
                    source_record,
                    observed_at=at,
                )
                if inspect.isawaitable(pub_result):
                    pub_result = await pub_result
                if hasattr(pub_result, "is_success") and not pub_result.is_success:
                    err = _extract_outcome_error(pub_result)
                    failed += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="private_companion",
                            accepted=False,
                            reason=f"source_publish_failed:{err}",
                            source_id=source_id,
                        )
                    )
                    continue

                ctx_key = str(getattr(target_ctx, "key", None) or user_id)
                opp_id = f"douyin-{_sha256_hex(f'{ctx_key}:{source_ref.source_id}')[:24]}"
                thought_id = f"douyin-thought-{_sha256_hex(source_ref.source_id)[:24]}"

                opportunity = v2_types.Opportunity(
                    opp_id,
                    target_ctx.scope,
                    at,
                    expires_at,
                )
                evidence = v2_types.EvidenceSnapshot(
                    target_ctx.scope,
                    at,
                    (source_ref,),
                )
                thought = v2_types.Thought(
                    thought_id,
                    opportunity,
                    v2_types.ThoughtKind.CONVERSATION,
                    summary_text,
                    evidence,
                    1.0,
                )
                intent = v2_types.ContactIntent(purpose, thought)

                contact_kwargs: dict[str, Any] = {
                    "role_instruction": role_instruction,
                    "selection_seed": opportunity.opportunity_id,
                    "automatic_origin": None,
                }
                if administrator_test:
                    contact_kwargs["administrator_test"] = True

                result = await application.proactive.contact(
                    target_ctx,
                    opportunity,
                    (intent,),
                    **contact_kwargs,
                )
                is_success = bool(getattr(result, "is_success", False))
                if is_success:
                    val = getattr(result, "value", None)
                    task = getattr(val, "task", None) if val is not None else None
                    task_id = _extract_task_id(result)

                    stop_code = (
                        getattr(val, "stop_code", None)
                        or getattr(val, "failure_code", None)
                        or getattr(val, "refused", None)
                    )
                    if not stop_code and task is not None:
                        task_state = getattr(task, "state", None)
                        if task_state is not None and str(task_state) != "succeeded":
                            stop_code = str(getattr(task, "reason", None) or f"task_{task_state}")

                    result_ref = (
                        str(getattr(task, "result_ref", None) or "")
                        if task is not None
                        else ""
                    )

                    if stop_code:
                        code_str = str(stop_code)
                        is_policy_skip = any(
                            token in code_str.lower()
                            for token in (
                                "budget",
                                "quiet",
                                "denied",
                                "disabled",
                                "cooldown",
                                "preference",
                                "skipped",
                                "concurrency",
                                "lane_full",
                            )
                        )
                        if is_policy_skip:
                            skipped += 1
                        else:
                            failed += 1
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=False,
                                skipped=is_policy_skip,
                                reason=code_str,
                                source_id=source_id,
                                opportunity_id=opp_id,
                                task_id=task_id,
                            )
                        )
                    elif result_ref.startswith("contact-skipped:"):
                        skipped += 1
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=False,
                                skipped=True,
                                reason="contact_skipped_by_companion",
                                source_id=source_id,
                                opportunity_id=opp_id,
                                task_id=task_id,
                            )
                        )
                    else:
                        delivered += 1
                        outcomes.append(
                            ShareTargetOutcome(
                                target_redacted=redacted,
                                channel="private_companion",
                                accepted=True,
                                reason="ok",
                                source_id=source_id,
                                opportunity_id=opp_id,
                                task_id=task_id,
                            )
                        )
                else:
                    err_code = _extract_outcome_error(result)
                    is_policy_skip = any(
                        token in err_code.lower()
                        for token in (
                            "budget",
                            "quiet",
                            "denied",
                            "disabled",
                            "cooldown",
                            "preference",
                            "no_feasible",
                        )
                    )
                    if is_policy_skip:
                        skipped += 1
                    else:
                        failed += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="private_companion",
                            accepted=False,
                            skipped=is_policy_skip,
                            reason=err_code,
                            source_id=source_id,
                            opportunity_id=opp_id,
                        )
                    )
            except Exception as exc:
                logger.exception("Path 1A proactive share failed for target %s", redacted)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="private_companion",
                        accepted=False,
                        reason=f"contact_exception:{type(exc).__name__}",
                    )
                )

        if platform_filter and not matched_any_platform and not outcomes:
            return ShareOutcome(
                accepted=False,
                channel="private_companion",
                reason=f"no_matching_platform_target:{_normalize_platform_filter(platform_filter)}",
            )

        if delivered > 0:
            overall_reason = "ok"
        elif skipped > 0 and failed == 0:
            overall_reason = outcomes[0].reason if len(outcomes) == 1 else "all_targets_skipped"
        else:
            overall_reason = outcomes[0].reason if len(outcomes) == 1 else "delivery_failed"

        return ShareOutcome(
            accepted=delivered > 0,
            channel="private_companion",
            reason=overall_reason,
            delivered_count=delivered,
            skipped_count=skipped,
            failed_count=failed,
            outcomes=outcomes,
        )

    def resolve_qq_target_umos(
        self,
        explicit_umos: Sequence[str] | None = None,
    ) -> list[str]:
        """Resolve paired QQ private UMO strings for direct media delivery (video_only / video_and_message)."""
        if explicit_umos:
            return [str(u).strip() for u in explicit_umos if str(u).strip()]

        resolved_umos: list[str] = []
        seen: set[str] = set()

        # 1. Discover paired QQ targets from private_companion (filtered strictly to QQ platforms)
        api, _src, _ver = self.discover_api()
        if api is not None:
            resolve_ctx = getattr(api, "mobile_target_context", None)
            target_ids = list(self.config.target_user_ids) or self._discover_pairing_targets(api)
            if callable(resolve_ctx):
                for uid in target_ids:
                    try:
                        triple = resolve_ctx(uid)
                    except Exception:
                        continue
                    if not (isinstance(triple, tuple) and len(triple) == 3):
                        continue
                    target_ctx = triple[2]
                    if not self._matches_platform_filter(target_ctx, "aiocqhttp"):
                        continue
                    scope = getattr(target_ctx, "scope", None)
                    platform_id = str(getattr(scope, "platform", "") or "default").strip()
                    native_id = str(getattr(scope, "native_scope_id", "") or uid).strip()
                    if platform_id and native_id:
                        umo = f"{platform_id}:FriendMessage:{native_id}"
                        if umo not in seen:
                            seen.add(umo)
                            resolved_umos.append(umo)

        # 2. Fallback to configured standalone_fallback_umos matching QQ
        if not resolved_umos:
            for umo in self.config.standalone_fallback_umos:
                if umo not in seen and self._matches_umo_platform_filter(umo, "aiocqhttp"):
                    seen.add(umo)
                    resolved_umos.append(umo)

        return resolved_umos

    async def send_qq_video_media(
        self,
        digest: VideoDigest,
        *,
        media_file_path: str | Path | None = None,
        note_image_paths: Sequence[str | Path] | None = None,
        cover_image_path: str | Path | None = None,
        max_mb: int = 40,
        target_umos: Sequence[str] | None = None,
    ) -> ShareOutcome:
        """Send MP4 video, note carousel images, or degraded cover + link directly to QQ private chat."""
        ctx = self.context
        if ctx is None or not callable(getattr(ctx, "send_message", None)):
            return ShareOutcome(
                accepted=False,
                channel="qq_media",
                reason="astrbot_context_unavailable",
            )

        umos = self.resolve_qq_target_umos(target_umos)
        if not umos:
            return ShareOutcome(
                accepted=False,
                channel="qq_media",
                reason="no_qq_target_umo",
            )

        canonical_url = digest.share_url or (
            f"https://www.douyin.com/{'note' if digest.media_type == 'note' else 'video'}/{digest.aweme_id}"
        )
        max_bytes = max(1, int(max_mb)) * 1_000_000

        chain_kind = "fallback_link"
        video_path: Path | None = Path(media_file_path) if media_file_path else None
        note_paths = [Path(p) for p in (note_image_paths or ()) if Path(p).is_file()]
        cover_path: Path | None = Path(cover_image_path) if cover_image_path else None

        if digest.media_type == "note" and note_paths:
            chain = self._build_images_chain(note_paths[:6])
            chain_kind = "note_images"
        elif video_path is not None and video_path.is_file() and video_path.stat().st_size <= max_bytes:
            chain = self._build_video_chain(video_path)
            chain_kind = "video_mp4"
        else:
            # Degrade cleanly to cover image + canonical link when video is oversize or unavailable
            degrade_note = (
                f"（视频超过 {max_mb}MB 限制，已转为封面+链接）"
                if (video_path is not None and video_path.is_file() and video_path.stat().st_size > max_bytes)
                else ""
            )
            title = digest.title_or_desc or digest.summary or f"抖音作品 {digest.aweme_id}"
            fallback_text = f"{title[:120]} {degrade_note}\n{canonical_url}".strip()
            if cover_path is not None and cover_path.is_file():
                chain = self._build_cover_and_text_chain(cover_path, fallback_text)
                chain_kind = "cover_and_link"
            else:
                chain = self._build_plain_chain(fallback_text)
                chain_kind = "link_only"

        outcomes: list[ShareTargetOutcome] = []
        delivered = 0
        failed = 0

        for umo in umos:
            redacted = redact_identifier(umo)
            try:
                sent = await ctx.send_message(umo, chain)
                if sent is False:
                    failed += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="qq_media",
                            accepted=False,
                            reason="platform_not_found",
                        )
                    )
                else:
                    delivered += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="qq_media",
                            accepted=True,
                            reason=chain_kind,
                        )
                    )
            except Exception as exc:
                logger.warning("send_qq_video_media failed for %s: %s", redacted, exc)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="qq_media",
                        accepted=False,
                        reason=f"qq_media_error:{type(exc).__name__}",
                    )
                )

        return ShareOutcome(
            accepted=delivered > 0,
            channel="qq_media",
            reason=chain_kind if delivered > 0 else (outcomes[0].reason if outcomes else "qq_media_failed"),
            delivered_count=delivered,
            failed_count=failed,
            outcomes=outcomes,
        )

    @staticmethod
    def _resolve_timestamp(application: Any, explicit_now: datetime | None) -> datetime:
        if explicit_now is not None:
            return _ensure_utc(explicit_now)
        app_now = getattr(application, "now", None)
        if callable(app_now):
            try:
                val = app_now()
                if isinstance(val, datetime):
                    return _ensure_utc(val)
            except Exception:
                pass
        return datetime.now(timezone.utc)

    @staticmethod
    def _check_proactive_denied(application: Any, target_ctx: Any, at: datetime) -> bool:
        fn = application.proactive.proactive_denied
        try:
            return bool(fn(target_ctx, at=at))
        except TypeError:
            return bool(fn(target_ctx))

    @staticmethod
    async def _resolve_role_instruction(
        *,
        api: Any,
        application: Any,
        target_ctx: Any,
    ) -> str:
        controller = getattr(api, "controller", None)
        native_ext = getattr(controller, "native_extensions", None) if controller is not None else None
        persona_guard = getattr(native_ext, "persona_guard", None) if native_ext is not None else None
        if callable(persona_guard):
            try:
                persona = persona_guard(target_ctx.scope, target_ctx.role_binding)
                if inspect.isawaitable(persona):
                    persona = await persona
                if isinstance(persona, Mapping):
                    prompt = str(persona.get("prompt") or "").strip()
                    if prompt:
                        return prompt
            except Exception as exc:
                logger.warning("persona_guard() failed, trying contact_schedule fallback: %s", exc)

        schedule = getattr(application, "contact_schedule", None)
        latest_fn = getattr(schedule, "latest_conversation", None) if schedule is not None else None
        if callable(latest_fn):
            try:
                latest = latest_fn(target_ctx)
                if inspect.isawaitable(latest):
                    latest = await latest
                if isinstance(latest, Mapping):
                    prompt = str(latest.get("role_instruction") or "").strip()
                    if prompt:
                        return prompt
            except Exception as exc:
                logger.warning("contact_schedule.latest_conversation() fallback failed: %s", exc)

        return ""

    async def _submit_via_path_1b(
        self,
        *,
        digest: VideoDigest,
        reason: str,
        platform_filter: str | None = None,
        include_url: bool = True,
        extra_context_note: str = "",
    ) -> ShareOutcome:
        """Standalone fallback using AstrBot Context.llm_generate + Context.send_message."""
        ctx = self.context
        if ctx is None or not callable(getattr(ctx, "send_message", None)):
            return ShareOutcome(
                accepted=False,
                channel="standalone",
                reason="astrbot_context_unavailable",
            )

        target_umos = [
            umo
            for umo in self.config.standalone_fallback_umos
            if self._matches_umo_platform_filter(umo, platform_filter)
        ]
        if not target_umos:
            return ShareOutcome(
                accepted=False,
                channel="standalone",
                reason=f"no_standalone_umo_for_platform:{_normalize_platform_filter(platform_filter) or 'all'}",
            )

        canonical_url = digest.share_url or (
            f"https://www.douyin.com/{'note' if digest.media_type == 'note' else 'video'}/{digest.aweme_id}"
        )

        outcomes: list[ShareTargetOutcome] = []
        delivered = 0
        failed = 0

        for umo in target_umos:
            redacted = redact_identifier(umo)
            try:
                text = await self._compose_standalone_message(
                    umo=umo,
                    digest=digest,
                    canonical_url=canonical_url,
                    reason=reason,
                    include_url=include_url,
                    extra_context_note=extra_context_note,
                )
                chain = self._build_plain_chain(text)
                sent = await ctx.send_message(umo, chain)
                if sent is False:
                    failed += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="standalone",
                            accepted=False,
                            reason="platform_not_found",
                        )
                    )
                else:
                    delivered += 1
                    outcomes.append(
                        ShareTargetOutcome(
                            target_redacted=redacted,
                            channel="standalone",
                            accepted=True,
                            reason="ok",
                        )
                    )
            except Exception as exc:
                logger.exception("Standalone Path 1B share failed for %s", redacted)
                failed += 1
                outcomes.append(
                    ShareTargetOutcome(
                        target_redacted=redacted,
                        channel="standalone",
                        accepted=False,
                        reason=f"standalone_error:{type(exc).__name__}",
                    )
                )

        return ShareOutcome(
            accepted=delivered > 0,
            channel="standalone",
            reason="ok" if delivered > 0 else (outcomes[0].reason if outcomes else "standalone_failed"),
            delivered_count=delivered,
            failed_count=failed,
            outcomes=outcomes,
        )

    async def _compose_standalone_message(
        self,
        *,
        umo: str,
        digest: VideoDigest,
        canonical_url: str,
        reason: str,
        include_url: bool = True,
        extra_context_note: str = "",
    ) -> str:
        ctx = self.context
        llm_generate = getattr(ctx, "llm_generate", None)
        if callable(llm_generate):
            provider_id = await self._resolve_standalone_provider_id(umo)
            if provider_id:
                url_rule = (
                    "并在末尾保留原链接。"
                    if include_url
                    else "无需在文案中重复附上链接。"
                )
                prompt = (
                    f"请根据以下已经看过的抖音作品信息，写一条自然、简短（80字以内）的中文分享消息，{url_rule}"
                    "不要编造未提及的内容。\n\n"
                    f"{digest.to_prompt_block(max_chars=1200)}"
                )
                if include_url:
                    prompt += f"\n链接：{canonical_url}"
                if reason.strip():
                    prompt += f"\n分享理由：{reason.strip()}"
                if extra_context_note.strip():
                    prompt += f"\n同步语境：{extra_context_note.strip()}"
                try:
                    resp = await llm_generate(
                        chat_provider_id=provider_id,
                        prompt=prompt,
                        system_prompt="你正在像朋友一样分享一条刚刷到的有趣抖音作品，语气自然简洁。",
                    )
                    generated = str(getattr(resp, "completion_text", None) or "").strip()
                    if generated:
                        if include_url and canonical_url not in generated:
                            generated = f"{generated}\n{canonical_url}"
                        return generated
                except Exception as exc:
                    logger.warning("Standalone llm_generate failed; falling back to template: %s", exc)

        title = digest.title_or_desc or digest.summary or f"作品 {digest.aweme_id}"
        author = f"@{digest.author_name} " if digest.author_name else ""
        snippet = digest.summary or title
        base = f"刚刷到一条挺有意思的抖音：{author}{snippet[:180]}"
        return f"{base}\n{canonical_url}" if include_url else base

    async def _resolve_standalone_provider_id(self, umo: str) -> str:
        if self.config.vision_provider_id:
            return self.config.vision_provider_id
        ctx = self.context
        get_current = getattr(ctx, "get_current_chat_provider_id", None)
        if callable(get_current):
            try:
                pid = await get_current(umo)
                if pid:
                    return str(pid)
            except Exception:
                pass
        get_all = getattr(ctx, "get_all_providers", None)
        if callable(get_all):
            try:
                providers = get_all() or []
                for prov in providers:
                    meta = prov.meta() if callable(getattr(prov, "meta", None)) else None
                    pid = getattr(meta, "id", None)
                    if pid:
                        return str(pid)
            except Exception:
                pass
        return ""

    @staticmethod
    def _build_plain_chain(text: str) -> Any:
        try:
            from astrbot.api.message_components import Plain
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Plain(text)])
        except ImportError:
            return {"type": "plain_chain", "text": text}

    @staticmethod
    def _build_video_chain(video_path: Path) -> Any:
        try:
            from astrbot.api.message_components import Video
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Video.fromFileSystem(str(video_path))])
        except ImportError:
            return {"type": "video_chain", "path": str(video_path)}

    @staticmethod
    def _build_images_chain(image_paths: Sequence[Path]) -> Any:
        try:
            from astrbot.api.message_components import Image
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Image.fromFileSystem(str(p)) for p in image_paths])
        except ImportError:
            return {"type": "images_chain", "paths": [str(p) for p in image_paths]}

    @staticmethod
    def _build_cover_and_text_chain(cover_path: Path, text: str) -> Any:
        try:
            from astrbot.api.message_components import Image, Plain
            from astrbot.core.message.message_event_result import MessageChain

            return MessageChain([Image.fromFileSystem(str(cover_path)), Plain(text)])
        except ImportError:
            return {"type": "cover_and_text_chain", "cover": str(cover_path), "text": text}
