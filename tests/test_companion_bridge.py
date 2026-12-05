"""Integration & unit tests for companion bridge, reactive hook, proactive loop, and schema."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import types
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from douyin_watch.companion.bridge import (
    PRIVATE_COMPANION_MAIN_MODULE,
    CompanionBridge,
    CompanionBridgeConfig,
    DouyinExtensionAPI,
    redact_identifier,
)
from douyin_watch.companion.proactive import (
    ProactiveBrowseOrchestrator,
    ProactiveConfig,
    score_browse_candidate,
)
from douyin_watch.companion.reactive import (
    CIRCUIT_BROWSER_CAPTCHA,
    DouyinWatchService,
    ReactiveConfig,
    ThumbnailLruCache,
)
from douyin_watch.models import (
    BrowseCandidate,
    DouyinAuthor,
    DouyinComment,
    DouyinMedia,
    DouyinRef,
    DouyinStats,
    HotTopic,
    VideoDigest,
    WatchConfig,
)
from douyin_watch.store import WatchStore
from douyin_watch.transport.base import CaptchaError

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Strict Fake private_companion v7.5.2 Dataclasses & Runtime
# ---------------------------------------------------------------------------


class FakeScopeKind(str, Enum):
    PRIVATE = "private"
    GROUP = "group"


@dataclass(frozen=True)
class FakeScopeRef:
    installation_id: str
    platform: str
    kind: FakeScopeKind
    native_scope_id: str


@dataclass(frozen=True)
class FakeAudienceRef:
    scope: FakeScopeRef
    recipients: tuple[str, ...]


@dataclass(frozen=True)
class FakeVersionRef:
    lineage_id: str
    revision: int

    def __post_init__(self) -> None:
        if self.revision < 1:
            raise ValueError("revision must be >= 1")


@dataclass(frozen=True)
class FakeSourceRef:
    source_id: str
    owner: str
    scope: FakeScopeRef
    version: FakeVersionRef
    issued_at: datetime
    expires_at: datetime | None = None

    def __post_init__(self) -> None:
        if self.issued_at.tzinfo is None:
            raise ValueError("issued_at must be timezone-aware UTC")
        if self.expires_at is not None and self.expires_at <= self.issued_at:
            raise ValueError("expires_at must be > issued_at")


class FakeGovernanceState(str, Enum):
    ACTIVE = "active"


@dataclass(frozen=True)
class FakeSourceRecord:
    reference: FakeSourceRef
    audience: FakeAudienceRef
    content_hash: str
    payload: str
    state: FakeGovernanceState = FakeGovernanceState.ACTIVE
    governance_revision: int = 1

    def __post_init__(self) -> None:
        if self.audience.scope != self.reference.scope:
            raise ValueError("audience.scope must match reference.scope")


@dataclass(frozen=True)
class FakeOpportunity:
    opportunity_id: str
    scope: FakeScopeRef
    opened_at: datetime
    expires_at: datetime

    def __post_init__(self) -> None:
        if self.expires_at <= self.opened_at:
            raise ValueError("expires_at must be > opened_at")


@dataclass(frozen=True)
class FakeEvidenceSnapshot:
    scope: FakeScopeRef
    captured_at: datetime
    sources: tuple[FakeSourceRef, ...] = ()
    assets: tuple[Any, ...] = ()


class FakeThoughtKind(str, Enum):
    CONVERSATION = "conversation"


@dataclass(frozen=True)
class FakeThought:
    thought_id: str
    opportunity: FakeOpportunity
    kind: FakeThoughtKind
    summary: str
    evidence: FakeEvidenceSnapshot
    weight: float = 1.0


@dataclass(frozen=True)
class FakeContactIntent:
    purpose: str
    thought: FakeThought

    def __post_init__(self) -> None:
        if self.thought.kind is not FakeThoughtKind.CONVERSATION:
            raise ValueError("ThoughtKind must be CONVERSATION")
        if len(self.thought.summary) > 8192:
            raise ValueError("summary too long")


def _real_companion_encode(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _real_companion_digest(value: Any) -> str:
    return hashlib.sha256(_real_companion_encode(value).encode("utf-8")).hexdigest()


@dataclass
class FakeFailure:
    code: str
    reason: str = ""


@dataclass
class FakeTaskRecord:
    task_id: str = "task-dy-001"
    state: str = "succeeded"
    result_ref: str = "contact-delivered:001"
    reason: str = ""


@dataclass
class FakeRunResult:
    task: FakeTaskRecord | None = field(default_factory=FakeTaskRecord)
    failure_code: str | None = None
    refused: str | None = None

    @property
    def stop_code(self) -> str | None:
        if self.failure_code:
            return self.failure_code
        if self.task is None:
            return self.refused or "task_not_admitted"
        return None if self.task.state == "succeeded" else (self.task.reason or "task_stopped")


@dataclass
class FakeOutcome:
    is_success: bool
    value: Any = None
    failure: FakeFailure | None = None


@dataclass
class FakeTargetContext:
    key: str
    scope: FakeScopeRef
    audience: FakeAudienceRef
    role_binding: dict[str, Any]


class FakeSourcesPort:
    def __init__(self) -> None:
        self.published: list[tuple[FakeSourceRecord, datetime]] = []
        self.by_id: dict[str, FakeSourceRecord] = {}

    def publish(self, record: FakeSourceRecord, *, observed_at: datetime) -> FakeOutcome:
        self.published.append((record, observed_at))
        self.by_id[record.reference.source_id] = record
        return FakeOutcome(is_success=True, value=record)


class FakeProactiveContacts:
    def __init__(
        self,
        *,
        denied: bool = False,
        contact_outcome: FakeOutcome | None = None,
    ) -> None:
        self.denied = denied
        self.contact_outcome = contact_outcome or FakeOutcome(
            is_success=True,
            value=FakeRunResult(task=FakeTaskRecord(task_id="task-dy-001")),
        )
        self.sources = FakeSourcesPort()
        self.denied_calls: list[tuple[Any, datetime | None]] = []
        self.contact_calls: list[dict[str, Any]] = []

    def proactive_denied(self, context: Any, *, at: datetime | None = None) -> bool:
        self.denied_calls.append((context, at))
        return self.denied

    async def contact(
        self,
        context: Any,
        opportunity: FakeOpportunity,
        intents: tuple[FakeContactIntent, ...],
        *,
        role_instruction: str,
        selection_seed: str,
        automatic_origin: Any = None,
        administrator_test: bool = False,
    ) -> FakeOutcome:
        # Mirror real companion_v2/proactive/service.py:506 strict content_hash verification!
        for intent in intents:
            for sref in intent.thought.evidence.sources:
                rec = self.sources.by_id.get(sref.source_id)
                if rec is None:
                    return FakeOutcome(
                        is_success=False,
                        failure=FakeFailure("contact_source_missing", "source not published"),
                    )
                if _real_companion_digest(rec.payload) != rec.content_hash:
                    return FakeOutcome(
                        is_success=False,
                        failure=FakeFailure(
                            "contact_source_changed",
                            "source payload digest mismatch",
                        ),
                    )
        self.contact_calls.append(
            {
                "context": context,
                "opportunity": opportunity,
                "intents": intents,
                "role_instruction": role_instruction,
                "selection_seed": selection_seed,
                "automatic_origin": automatic_origin,
                "administrator_test": administrator_test,
            }
        )
        return self.contact_outcome


class FakeNativeExtensions:
    def __init__(
        self,
        *,
        persona_prompt: str = "你是温柔俏皮的陪伴女友，说话自然简短。",
        fail_persona_guard: bool = False,
        reality_active: bool = True,
    ) -> None:
        self.persona_prompt = persona_prompt
        self.fail_persona_guard = fail_persona_guard
        self.reality_active = reality_active
        self.persona_guard_calls: list[tuple[Any, Any]] = []

    async def persona_guard(self, scope: Any, role_binding: Any) -> dict[str, Any]:
        self.persona_guard_calls.append((scope, role_binding))
        if self.fail_persona_guard:
            raise RuntimeError("persona_guard temporarily unavailable")
        return {"prompt": self.persona_prompt}

    def active_service(self, name: str) -> Any:
        if name == "reality" and self.reality_active:
            return object()
        return None


class FakeCompanionAPI:
    def __init__(
        self,
        *,
        targets: tuple[str, ...] = ("1000123456",),
        denied: bool = False,
        fail_persona_guard: bool = False,
        reality_active: bool = True,
        fallback_role_instruction: str = "",
    ) -> None:
        self.version = "7.5.2"
        self._targets = targets
        self.proactive = FakeProactiveContacts(denied=denied)
        self.native_extensions = FakeNativeExtensions(
            fail_persona_guard=fail_persona_guard,
            reality_active=reality_active,
        )
        self.fallback_role_instruction = fallback_role_instruction
        self.application = types.SimpleNamespace(
            proactive=self.proactive,
            now=lambda: datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc),
            contact_schedule=types.SimpleNamespace(
                latest_conversation=lambda _ctx: (
                    {"role_instruction": self.fallback_role_instruction}
                    if self.fallback_role_instruction
                    else None
                )
            ),
        )
        self.controller = types.SimpleNamespace(
            _terminated=False,
            native_extensions=self.native_extensions,
            session=types.SimpleNamespace(application=self.application),
        )

    def mobile_pairing_candidates(self) -> tuple[str, ...]:
        return self._targets

    def mobile_target_context(self, user_id: str) -> tuple[Any, Any, FakeTargetContext] | None:
        if user_id not in self._targets:
            return None
        scope = FakeScopeRef(
            installation_id="inst-1",
            platform="aiocqhttp",
            kind=FakeScopeKind.PRIVATE,
            native_scope_id=user_id,
        )
        ctx = FakeTargetContext(
            key=f"private:{user_id}",
            scope=scope,
            audience=FakeAudienceRef(scope=scope, recipients=(f"human:{user_id}",)),
            role_binding={"role": "girlfriend", "revision": 1},
        )
        return self.controller.session, self.application, ctx


def _install_fake_companion_modules(
    monkeypatch: pytest.MonkeyPatch,
    api: FakeCompanionAPI | None,
    *,
    register_main_module: bool = True,
) -> None:
    """Inject fake companion_v2 dataclasses and optional private_companion main module."""
    refs_mod = types.ModuleType("companion_v2.foundation.refs")
    refs_mod.SourceRef = FakeSourceRef  # type: ignore[attr-defined]
    refs_mod.VersionRef = FakeVersionRef  # type: ignore[attr-defined]

    sources_mod = types.ModuleType("companion_v2.sources.models")
    sources_mod.SourceRecord = FakeSourceRecord  # type: ignore[attr-defined]
    sources_mod.GovernanceState = FakeGovernanceState  # type: ignore[attr-defined]

    proactive_mod = types.ModuleType("companion_v2.proactive.models")
    proactive_mod.Opportunity = FakeOpportunity  # type: ignore[attr-defined]
    proactive_mod.EvidenceSnapshot = FakeEvidenceSnapshot  # type: ignore[attr-defined]
    proactive_mod.Thought = FakeThought  # type: ignore[attr-defined]
    proactive_mod.ThoughtKind = FakeThoughtKind  # type: ignore[attr-defined]

    contact_mod = types.ModuleType("companion_v2.proactive.contact_models")
    contact_mod.ContactIntent = FakeContactIntent  # type: ignore[attr-defined]

    exec_mod = types.ModuleType("companion_v2.execution.models")
    exec_mod.encode = _real_companion_encode  # type: ignore[attr-defined]
    exec_mod.digest = _real_companion_digest  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "companion_v2", types.ModuleType("companion_v2"))
    monkeypatch.setitem(sys.modules, "companion_v2.foundation", types.ModuleType("companion_v2.foundation"))
    monkeypatch.setitem(sys.modules, "companion_v2.foundation.refs", refs_mod)
    monkeypatch.setitem(sys.modules, "companion_v2.sources", types.ModuleType("companion_v2.sources"))
    monkeypatch.setitem(sys.modules, "companion_v2.sources.models", sources_mod)
    monkeypatch.setitem(sys.modules, "companion_v2.proactive", types.ModuleType("companion_v2.proactive"))
    monkeypatch.setitem(sys.modules, "companion_v2.proactive.models", proactive_mod)
    monkeypatch.setitem(sys.modules, "companion_v2.proactive.contact_models", contact_mod)
    monkeypatch.setitem(sys.modules, "companion_v2.execution", types.ModuleType("companion_v2.execution"))
    monkeypatch.setitem(sys.modules, "companion_v2.execution.models", exec_mod)

    if register_main_module and api is not None:
        main_mod = types.ModuleType(PRIVATE_COMPANION_MAIN_MODULE)
        main_mod.PLUGIN_VERSION = "7.5.2"  # type: ignore[attr-defined]
        main_mod.get_private_companion_api = lambda: api  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, main_mod)
    else:
        monkeypatch.delitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, raising=False)


def _sample_digest(aweme_id: str = "7660875690212492466") -> VideoDigest:
    return VideoDigest(
        aweme_id=aweme_id,
        media_type="video",
        title_or_desc="橘猫半夜偷吃冻干被当场抓包 #萌宠 #猫咪",
        author_name="阿橘日常",
        share_url=f"https://www.douyin.com/video/{aweme_id}",
        duration_s=18.5,
        summary="一只圆滚滚的橘猫踮脚拉开零食柜偷吃冻干，被主人开灯抓包后立刻假装舔爪子装无辜。",
        visual_highlights=["[帧1] 客厅昏暗灯光下橘猫双脚站立扒拉抽屉", "[帧3] 开灯瞬间猫咪瞳孔放大僵住"],
        spoken_points=["主人笑着说：我就知道半夜嘎吱响是你"],
        mood_and_bgm="轻松搞笑，配乐为俏皮卡农变奏",
        notable_comments=["评论区都在调侃这演技值得奥斯卡"],
        tags=["萌宠", "橘猫", "搞笑"],
        confidence="high",
        mode_used="keyframes_only",
        analysis_depth="standard",
        provider_id="gemini/gemini-4-hydrogen",
        tokens_est=1450,
    )


def _sample_media(aweme_id: str = "7660875690212492466") -> DouyinMedia:
    return DouyinMedia(
        aweme_id=aweme_id,
        media_type="video",
        desc="橘猫半夜偷吃冻干被当场抓包 #萌宠 #猫咪",
        share_url=f"https://www.douyin.com/video/{aweme_id}",
        duration_ms=18500,
        author=DouyinAuthor(uid="u100", nickname="阿橘日常"),
        stats=DouyinStats(digg_count=25400, comment_count=1320, share_count=880, collect_count=4100),
        tags=["萌宠", "猫咪"],
        music_title="俏皮小步舞曲",
        music_author="轻音乐馆",
        play_urls_lowbr=["https://example.invalid/lowbr.mp4"],
        comments=[
            DouyinComment(cid="c1", text="这演技值得奥斯卡", author_name="路人甲", digg_count=520)
        ],
    )


# ---------------------------------------------------------------------------
# 1. CompanionBridge Path 1A Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_path_1a_publishes_source_and_calls_contact(monkeypatch: pytest.MonkeyPatch) -> None:
    api = FakeCompanionAPI(targets=("1000123456",), denied=False)
    _install_fake_companion_modules(monkeypatch, api)

    bridge = CompanionBridge(
        context=None,
        config={
            "companion": {
                "prefer_private_companion": True,
                "source_owner": "douyin.video",
                "contact_purpose": "chat",
                "target_user_ids": [],
            },
            "proactive": {"standalone_fallback_umos": ["default:FriendMessage:999999"]},
        },
    )

    digest = _sample_digest()
    outcome = await bridge.submit_proactive_share(digest, reason="匹配兴趣标签：萌宠")

    assert outcome.accepted is True
    assert outcome.channel == "private_companion"
    assert outcome.delivered_count == 1
    assert outcome.skipped_count == 0
    assert outcome.failed_count == 0
    assert len(outcome.outcomes) == 1
    assert outcome.outcomes[0].target_redacted == "10***56"
    assert outcome.outcomes[0].task_id == "task-dy-001"
    assert "1000123456" not in json.dumps(outcome.to_dict(), ensure_ascii=False)

    # Verify exact SourceRecord published (content_hash must match companion_v2.execution.models.digest!)
    assert len(api.proactive.sources.published) == 1
    record, observed_at = api.proactive.sources.published[0]
    assert record.reference.owner == "douyin.video"
    assert record.state is FakeGovernanceState.ACTIVE
    assert record.governance_revision == 1
    assert record.content_hash == _real_companion_digest(record.payload)
    assert record.content_hash != hashlib.sha256(record.payload.encode("utf-8")).hexdigest()
    parsed_payload = json.loads(record.payload)
    assert parsed_payload["aweme_id"] == digest.aweme_id
    assert parsed_payload["share_url"] == digest.share_url
    assert observed_at.tzinfo == timezone.utc

    # Verify exact ProactiveContacts.contact() call
    assert len(api.proactive.contact_calls) == 1
    call = api.proactive.contact_calls[0]
    assert call["automatic_origin"] is None
    assert call["role_instruction"] == "你是温柔俏皮的陪伴女友，说话自然简短。"
    assert call["selection_seed"] == call["opportunity"].opportunity_id
    assert len(call["intents"]) == 1
    intent = call["intents"][0]
    assert intent.purpose == "chat"
    assert intent.thought.kind is FakeThoughtKind.CONVERSATION
    assert digest.share_url in intent.thought.summary
    assert "橘猫" in intent.thought.summary
    assert intent.thought.evidence.sources == (record.reference,)


@pytest.mark.asyncio
async def test_path_1a_proactive_denied_skips_without_contact_or_standalone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeCompanionAPI(targets=("1000123456",), denied=True)
    _install_fake_companion_modules(monkeypatch, api)

    sent_standalone: list[Any] = []

    class FakeContext:
        async def send_message(self, umo: str, chain: Any) -> bool:
            sent_standalone.append((umo, chain))
            return True

    bridge = CompanionBridge(
        context=FakeContext(),
        config={
            "companion": {"prefer_private_companion": True},
            "proactive": {"standalone_fallback_umos": ["default:FriendMessage:1000123456"]},
        },
    )

    outcome = await bridge.submit_proactive_share(_sample_digest())

    assert outcome.accepted is False
    assert outcome.channel == "private_companion"
    assert outcome.skipped_count == 1
    assert outcome.reason == "proactive_denied"
    assert len(api.proactive.sources.published) == 0
    assert len(api.proactive.contact_calls) == 0
    # Must NOT bypass quiet hours / proactive_denied by falling back to standalone!
    assert len(sent_standalone) == 0


@pytest.mark.asyncio
async def test_path_1a_star_registry_discovery_and_schedule_persona_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = FakeCompanionAPI(
        targets=("2000987654",),
        fail_persona_guard=True,
        fallback_role_instruction="备用会话人格指令",
    )
    # Remove sys.modules main entry to test context.get_registered_star fallback
    _install_fake_companion_modules(monkeypatch, api, register_main_module=False)

    fake_star_meta = types.SimpleNamespace(
        version="7.5.2",
        star_cls=types.SimpleNamespace(extension_api=api),
    )

    class FakeContext:
        def get_registered_star(self, name: str) -> Any:
            if name == "astrbot_plugin_private_companion":
                return fake_star_meta
            return None

    bridge = CompanionBridge(context=FakeContext(), config={})
    status = bridge.status()
    assert status["private_companion_loaded"] is True
    assert status["discovery_source"] == "star_registry"
    assert status["path_1a_available"] is True
    assert status["pairing_targets_redacted"] == ["20***54"]
    assert status["reality_fallback_active"] is True

    # Sync extension_api exposure check
    ext_api = DouyinExtensionAPI("0.1.0", bridge)
    ext_status = ext_api.companion_v2_status()
    assert ext_status["schema"] == "douyin.watch.status.v1"
    assert ext_status["bridge"]["path_1a_available"] is True

    outcome = await bridge.submit_proactive_share(_sample_digest())
    assert outcome.accepted is True
    assert api.proactive.contact_calls[0]["role_instruction"] == "备用会话人格指令"


def test_reserved_source_owner_is_sanitized() -> None:
    for reserved in ("proactive.news", "proactive.weather", "proactive.journal", "proactive.activity"):
        cfg = CompanionBridgeConfig.from_plugin_config(
            {"companion": {"source_owner": reserved, "contact_purpose": "invalid_purpose"}}
        )
        assert cfg.source_owner == "douyin.video"
        assert cfg.contact_purpose == "chat"
    assert redact_identifier("default:FriendMessage:123456789") == "default:FriendMessage:12***89"


@pytest.mark.asyncio
async def test_path_1a_handles_run_result_skips_worker_stops_and_failure_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Case 1: Outcome.success(RunResult) where companion LLM/PersonaJudge skipped the contact
    api_skip = FakeCompanionAPI(targets=("1000123456",))
    api_skip.proactive.contact_outcome = FakeOutcome(
        is_success=True,
        value=FakeRunResult(
            task=FakeTaskRecord(
                task_id="task-skip-1",
                state="succeeded",
                result_ref="contact-skipped:persona_judge",
            )
        ),
    )
    _install_fake_companion_modules(monkeypatch, api_skip)
    bridge = CompanionBridge(context=None, config={})
    res_skip = await bridge.submit_proactive_share(_sample_digest())
    assert res_skip.accepted is False
    assert res_skip.delivered_count == 0
    assert res_skip.skipped_count == 1
    assert res_skip.reason == "contact_skipped_by_companion"

    # Case 2: Outcome.success(RunResult) where worker stopped/timed out (stop_code non-None)
    api_stop = FakeCompanionAPI(targets=("1000123456",))
    api_stop.proactive.contact_outcome = FakeOutcome(
        is_success=True,
        value=FakeRunResult(
            task=FakeTaskRecord(task_id="task-fail-1", state="failed", reason="model_timeout"),
            failure_code="model_timeout",
        ),
    )
    _install_fake_companion_modules(monkeypatch, api_stop)
    res_stop = await bridge.submit_proactive_share(_sample_digest())
    assert res_stop.accepted is False
    assert res_stop.delivered_count == 0
    assert res_stop.failed_count == 1
    assert res_stop.reason == "model_timeout"

    # Case 3: Outcome.failed using Failure.reason (matching real companion_v2.foundation.outcome.Failure)
    api_fail = FakeCompanionAPI(targets=("1000123456",))
    api_fail.proactive.contact_outcome = FakeOutcome(
        is_success=False,
        failure=FakeFailure(code="contact_budget_exhausted", reason="daily cap reached"),
    )
    _install_fake_companion_modules(monkeypatch, api_fail)
    res_fail = await bridge.submit_proactive_share(_sample_digest())
    assert res_fail.accepted is False
    assert res_fail.skipped_count == 1
    assert "contact_budget_exhausted" in res_fail.reason
    assert "daily cap reached" in res_fail.reason


# ---------------------------------------------------------------------------
# 2. Path 1B Standalone Fallback Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_path_1b_standalone_fallback_when_companion_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, PRIVATE_COMPANION_MAIN_MODULE, raising=False)
    monkeypatch.delitem(sys.modules, "companion_v2", raising=False)

    llm_calls: list[dict[str, Any]] = []
    sent_messages: list[tuple[str, Any]] = []

    class FakeStandaloneContext:
        def get_registered_star(self, _name: str) -> Any:
            return None

        async def get_current_chat_provider_id(self, _umo: str) -> str:
            return "gemini/gemini-4-hydrogen"

        async def llm_generate(self, **kwargs: Any) -> Any:
            llm_calls.append(kwargs)
            return types.SimpleNamespace(completion_text="哈哈快看这只偷吃冻干的橘猫！")

        async def send_message(self, umo: str, chain: Any) -> bool:
            sent_messages.append((umo, chain))
            return True

    bridge = CompanionBridge(
        context=FakeStandaloneContext(),
        config={
            "companion": {"prefer_private_companion": True},
            "proactive": {"standalone_fallback_umos": ["default:FriendMessage:555666777"]},
        },
    )

    status = bridge.status()
    assert status["private_companion_loaded"] is False
    assert status["path_1a_available"] is False
    assert status["standalone_fallback_configured"] is True

    digest = _sample_digest()
    outcome = await bridge.submit_proactive_share(digest, reason="独立测试")
    assert outcome.accepted is True
    assert outcome.channel == "standalone"
    assert outcome.delivered_count == 1
    assert len(llm_calls) == 1
    assert llm_calls[0]["chat_provider_id"] == "gemini/gemini-4-hydrogen"
    assert len(sent_messages) == 1
    umo, chain = sent_messages[0]
    assert umo == "default:FriendMessage:555666777"
    # Canonical Douyin URL must always be appended/preserved
    chain_text = (
        chain["text"]
        if isinstance(chain, dict)
        else "".join(getattr(c, "text", "") for c in getattr(chain, "chain", []))
    )
    assert digest.share_url in chain_text


# ---------------------------------------------------------------------------
# 3. Reactive on_llm_request Handler & Thumbnail LRU Cache Tests
# ---------------------------------------------------------------------------


class _FakeHttpTransport:
    def __init__(
        self,
        *,
        media: DouyinMedia | None = None,
        delay_s: float = 0.0,
        error: Exception | None = None,
    ) -> None:
        self.media = media or _sample_media()
        self.delay_s = delay_s
        self.error = error
        self.fetch_calls: list[str] = []

    async def resolve_ref(self, ref_or_url: str | DouyinRef) -> DouyinRef:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        if isinstance(ref_or_url, DouyinRef):
            return DouyinRef(
                raw_url=ref_or_url.raw_url,
                aweme_id=ref_or_url.aweme_id or self.media.aweme_id,
                media_hint=ref_or_url.media_hint,
                source=ref_or_url.source,
            )
        return DouyinRef(raw_url=str(ref_or_url), aweme_id=self.media.aweme_id)

    async def fetch_media(
        self,
        ref_or_id: str | DouyinRef,
        *,
        include_comments: bool = True,
        comment_count: int = 8,
    ) -> DouyinMedia:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.error is not None:
            raise self.error
        aweme_id = ref_or_id.aweme_id if isinstance(ref_or_id, DouyinRef) else str(ref_or_id)
        self.fetch_calls.append(str(aweme_id))
        return self.media

    async def download_video(self, media: DouyinMedia, dst_path: Path, **_kwargs: Any) -> Path:
        dst_path.write_bytes(b"\x00" * 2048)
        return dst_path

    async def fetch_hot_search(self, *, limit: int = 10) -> list[HotTopic]:
        return [HotTopic(word="秋季萌宠大赛", hot_value=9800000, position=1)][:limit]


class _FakeUnderstandEngine:
    def __init__(self, digest: VideoDigest | None = None) -> None:
        self.digest = digest or _sample_digest()
        self.calls: list[str] = []

    async def understand(self, media: DouyinMedia, **_kwargs: Any) -> VideoDigest:
        self.calls.append(media.aweme_id)
        return self.digest


@dataclass
class _FakeProviderRequest:
    prompt: str = ""
    extra_user_content_parts: list[Any] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)


def _extract_part_text(part: Any) -> str:
    if isinstance(part, dict):
        return str(part.get("text") or "")
    return str(getattr(part, "text", "") or "")


def _extract_part_image_url(part: Any) -> str:
    if isinstance(part, dict) and part.get("type") == "image_url":
        iu = part.get("image_url")
        return str(iu.get("url") if isinstance(iu, dict) else "")
    if getattr(part, "type", "") == "image_url":
        iu = getattr(part, "image_url", None)
        return str(getattr(iu, "url", "") or "")
    return ""


@pytest.mark.asyncio
async def test_reactive_handles_plain_url_and_qq_json_card_and_keyframes(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "test.sqlite3")
    await store.initialize()
    try:
        thumb_dir = tmp_path / "thumbs"
        # Pre-seed a small real JPEG in thumb cache to simulate cached keyframe
        src_img = tmp_path / "frame1.jpg"
        Image.new("RGB", (64, 64), color=(240, 150, 80)).save(src_img, format="JPEG")
        cache = ThumbnailLruCache(thumb_dir)
        cache.save_images("7660875690212492466", [src_img], limit=2)

        http = _FakeHttpTransport()
        engine = _FakeUnderstandEngine()
        service = DouyinWatchService(
            context=None,
            http_transport=http,  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(temp_dir=str(tmp_path / "work")),
            reactive_config=ReactiveConfig(
                enable=True,
                auto_inject_on_link=True,
                inject_keyframes_to_chat=True,
                max_chat_keyframes=2,
                request_timeout_s=10.0,
            ),
            thumb_cache_dir=thumb_dir,
        )

        # Case A: Plain Douyin share text
        event_plain = types.SimpleNamespace(
            message_str="快看这个超搞笑 https://v.douyin.com/L4NpDJ6/ 复制打开抖音",
            unified_msg_origin="default:FriendMessage:1001",
            message_obj=types.SimpleNamespace(message=[], type="FriendMessage", group_id=""),
        )
        req_plain = _FakeProviderRequest(prompt=event_plain.message_str)

        results = await service.handle_llm_request(event_plain, req_plain)
        assert len(results) == 1
        assert len(req_plain.extra_user_content_parts) >= 1
        injected_text = _extract_part_text(req_plain.extra_user_content_parts[0])
        assert "完全忽略" in injected_text
        assert "web.read" in injected_text
        assert "阿橘日常" in injected_text
        assert "橘猫" in injected_text
        assert "https://www.douyin.com/video/7660875690212492466" in injected_text

        # Idempotent: second call on same req must not duplicate
        count_before = len(req_plain.extra_user_content_parts)
        second = await service.handle_llm_request(event_plain, req_plain)
        assert second == []
        assert len(req_plain.extra_user_content_parts) == count_before

        # Case B: QQ Mini-Program JSON card (hits SQLite cache + attaches cached keyframe ImageURLPart)
        qq_card = json.dumps(
            {
                "app": "com.tencent.structmsg",
                "meta": {
                    "news": {
                        "title": "橘猫偷吃冻干",
                        "qqdocurl": "https://www.douyin.com/video/7660875690212492466",
                    }
                },
            },
            ensure_ascii=False,
        )

        class Json:
            def __init__(self, data: str) -> None:
                self.type = "json"
                self.data = data

        event_card = types.SimpleNamespace(
            message_str="",
            unified_msg_origin="default:FriendMessage:1002",
            message_obj=types.SimpleNamespace(
                message=[Json(qq_card)], type="FriendMessage", group_id=""
            ),
        )
        req_card = _FakeProviderRequest(prompt="")

        card_results = await service.handle_llm_request(event_card, req_card)
        assert len(card_results) == 1
        assert card_results[0].from_cache is True
        img_uris = [
            uri
            for part in req_card.extra_user_content_parts
            if (uri := _extract_part_image_url(part))
        ]
        assert len(img_uris) == 1
        assert img_uris[0].startswith("data:image/jpeg;base64,")
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_reactive_never_crashes_on_timeout_or_error_or_group_ignore(tmp_path: Path) -> None:
    store = WatchStore(tmp_path / "err.sqlite3")
    await store.initialize()
    try:
        # 1. Timeout must return cleanly without raising
        slow_http = _FakeHttpTransport(delay_s=2.0)
        service_slow = DouyinWatchService(
            context=None,
            http_transport=slow_http,  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(request_timeout_s=0.1),
            thumb_cache_dir=tmp_path / "thumbs_slow",
        )
        event = types.SimpleNamespace(
            message_str="https://www.douyin.com/video/7660875690212492466",
            unified_msg_origin="default:FriendMessage:1001",
            message_obj=types.SimpleNamespace(message=[], type="FriendMessage", group_id=""),
        )
        req = _FakeProviderRequest()
        res_timeout = await service_slow.handle_llm_request(event, req)
        assert res_timeout == []
        assert req.extra_user_content_parts == []

        # 2. Transport error must return cleanly without raising
        broken_http = _FakeHttpTransport(error=RuntimeError("network down"))
        service_err = DouyinWatchService(
            context=None,
            http_transport=broken_http,  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(request_timeout_s=5.0),
            thumb_cache_dir=tmp_path / "thumbs_err",
        )
        res_err = await service_err.handle_llm_request(event, req)
        assert res_err == []

        # 3. ignore_groups=True skips group messages
        service_grp = DouyinWatchService(
            context=None,
            http_transport=_FakeHttpTransport(),  # type: ignore[arg-type]
            browser_transport=None,
            understand_engine=_FakeUnderstandEngine(),  # type: ignore[arg-type]
            store=store,
            watch_config=WatchConfig(),
            reactive_config=ReactiveConfig(ignore_groups=True),
            thumb_cache_dir=tmp_path / "thumbs_grp",
        )
        group_event = types.SimpleNamespace(
            message_str="https://www.douyin.com/video/7660875690212492466",
            unified_msg_origin="default:GroupMessage:88888",
            message_obj=types.SimpleNamespace(message=[], type="GroupMessage", group_id="88888"),
        )
        res_grp = await service_grp.handle_llm_request(group_event, req)
        assert res_grp == []
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 4. Proactive Browse Orchestrator Tests
# ---------------------------------------------------------------------------


class _FakeBrowserTransport:
    def __init__(
        self,
        *,
        candidates: list[BrowseCandidate] | None = None,
        raise_captcha: bool = False,
    ) -> None:
        self.candidates = candidates or []
        self.raise_captcha = raise_captcha
        self.search_calls: list[str] = []
        self.feed_calls: int = 0

    async def browse_feed(self, *, limit: int = 10) -> list[BrowseCandidate]:
        self.feed_calls += 1
        if self.raise_captcha:
            raise CaptchaError("secsdk-captcha triggered")
        return self.candidates[:limit]

    async def search_videos(self, keyword: str, *, limit: int = 10) -> list[BrowseCandidate]:
        self.search_calls.append(keyword)
        if self.raise_captcha:
            raise CaptchaError("secsdk-captcha triggered")
        return self.candidates[:limit]


@pytest.mark.asyncio
async def test_proactive_triage_watch_share_and_captcha_breaker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api = FakeCompanionAPI(targets=("1000123456",), denied=False)
    _install_fake_companion_modules(monkeypatch, api)

    store = WatchStore(tmp_path / "proactive.sqlite3")
    await store.initialize()
    try:
        good_media = _sample_media("7660875690212492466")
        ad_cand = BrowseCandidate(
            aweme_id="7660875690212490001",
            desc="限时特惠秒杀点击左下角小黄车 #广告",
            author_name="带货号",
            duration_s=20.0,
            stats=DouyinStats(digg_count=99999),
            source_channel="feed",
        )
        good_cand = BrowseCandidate.from_media(good_media, source_channel="feed")

        http = _FakeHttpTransport(media=good_media)
        browser = _FakeBrowserTransport(candidates=[ad_cand, good_cand])
        engine = _FakeUnderstandEngine(digest=_sample_digest(good_media.aweme_id))
        watch_cfg = WatchConfig(temp_dir=str(tmp_path / "work"), browser_enabled=True)
        reactive_svc = DouyinWatchService(
            context=None,
            http_transport=http,  # type: ignore[arg-type]
            browser_transport=browser,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=watch_cfg,
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        bridge = CompanionBridge(context=None, config={"companion": {"prefer_private_companion": True}})
        orchestrator = ProactiveBrowseOrchestrator(
            http_transport=http,  # type: ignore[arg-type]
            browser_transport=browser,  # type: ignore[arg-type]
            watch_service=reactive_svc,
            bridge=bridge,
            store=store,
            watch_config=watch_cfg,
            proactive_config=ProactiveConfig(
                browse_sources=["feed"],
                interests=["橘猫", "萌宠"],
                daily_share_limit=2,
                daily_watch_limit=10,
                dry_run=False,
            ),
        )

        # Run 1: filters ad_cand, watches good_cand, shares via Path 1A
        res1 = await orchestrator.run_once()
        assert res1.status == "shared"
        assert res1.candidates_discovered == 2
        assert res1.candidates_after_triage == 1
        assert res1.share_outcome is not None and res1.share_outcome.accepted is True
        usage = await store.get_daily_usage()
        assert usage["watches"] == 1
        assert usage["shares"] == 1

        # Run 2: same candidates now deduplicated by SQLite Layer 1!
        res2 = await orchestrator.run_once()
        assert res2.status == "no_new_candidates"
        assert res2.candidates_after_triage == 0

        # Captcha error trips circuit breaker cleanly without retrying
        browser.raise_captcha = True
        res3 = await orchestrator.run_once(keyword="新话题")
        assert res3.status == "no_new_candidates"
        is_open, reason, _rem = await store.is_circuit_open(CIRCUIT_BROWSER_CAPTCHA)
        assert is_open is True
        assert "secsdk-captcha" in reason

        # Lifecycle start/stop produces zero zombie tasks
        orchestrator.start()
        assert orchestrator.is_running is True
        await orchestrator.stop()
        assert orchestrator.is_running is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_proactive_daily_share_limit_zero_blocks_sharing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api = FakeCompanionAPI(targets=("1000123456",), denied=False)
    _install_fake_companion_modules(monkeypatch, api)

    store = WatchStore(tmp_path / "zero_share.sqlite3")
    await store.initialize()
    try:
        good_media = _sample_media("7660875690212492467")
        cand = BrowseCandidate.from_media(good_media, source_channel="feed")
        http = _FakeHttpTransport(media=good_media)
        browser = _FakeBrowserTransport(candidates=[cand])
        engine = _FakeUnderstandEngine(digest=_sample_digest(good_media.aweme_id))
        watch_cfg = WatchConfig(
            temp_dir=str(tmp_path / "work"),
            browser_enabled=True,
            daily_share_cap=2,
        )
        reactive_svc = DouyinWatchService(
            context=None,
            http_transport=http,  # type: ignore[arg-type]
            browser_transport=browser,  # type: ignore[arg-type]
            understand_engine=engine,  # type: ignore[arg-type]
            store=store,
            watch_config=watch_cfg,
            reactive_config=ReactiveConfig(inject_keyframes_to_chat=False),
            thumb_cache_dir=tmp_path / "thumbs",
        )
        bridge = CompanionBridge(context=None, config={"companion": {"prefer_private_companion": True}})
        orchestrator = ProactiveBrowseOrchestrator(
            http_transport=http,  # type: ignore[arg-type]
            browser_transport=browser,  # type: ignore[arg-type]
            watch_service=reactive_svc,
            bridge=bridge,
            store=store,
            watch_config=watch_cfg,
            proactive_config=ProactiveConfig(
                browse_sources=["feed"],
                daily_share_limit=0,
                daily_watch_limit=10,
                dry_run=False,
            ),
        )

        res = await orchestrator.run_once()
        assert res.status == "watched_share_capped"
        assert res.digest is not None
        assert res.share_outcome is None
        assert len(api.proactive.contact_calls) == 0
        usage = await store.get_daily_usage()
        assert usage["watches"] == 1
        assert usage["shares"] == 0
    finally:
        await store.close()


def test_stage0_candidate_scoring() -> None:
    cand_interest = BrowseCandidate(
        aweme_id="7660875690212492466",
        desc="超可爱的橘猫日常剪辑",
        duration_s=30.0,
        stats=DouyinStats(digg_count=1000, comment_count=80),
        tags=["萌宠"],
    )
    ok, score, reason = score_browse_candidate(cand_interest, interests=["橘猫"])
    assert ok is True
    assert score > 5.0
    assert "interests=1" in reason

    cand_too_long = BrowseCandidate(
        aweme_id="7660875690212492499",
        desc="两小时电影解说",
        duration_s=900.0,
    )
    ok2, _score2, reason2 = score_browse_candidate(cand_too_long, interests=[], max_duration_s=300.0)
    assert ok2 is False
    assert "duration_exceeded" in reason2


# ---------------------------------------------------------------------------
# 5. Schema, Metadata & UTF-8 No-BOM Structural Validation
# ---------------------------------------------------------------------------


def test_conf_schema_and_metadata_defaults_and_utf8_no_bom() -> None:
    schema_path = PLUGIN_ROOT / "_conf_schema.json"
    meta_path = PLUGIN_ROOT / "metadata.yaml"
    req_path = PLUGIN_ROOT / "requirements.txt"

    for p in (schema_path, meta_path, req_path, PLUGIN_ROOT / "main.py"):
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{p.name} must be UTF-8 without BOM"

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for section in (
        "reactive",
        "extract",
        "understanding",
        "browser",
        "proactive",
        "dm",
        "companion",
        "policy",
    ):
        assert section in schema, f"Missing schema section {section}"

    # Verify verified safe production defaults & AstrBot 4.29.4 native provider card-pickers (#15, #41)
    assert schema["understanding"]["items"]["vision_provider_id"]["default"] == ""
    assert schema["understanding"]["items"]["vision_provider_id"]["_special"] == "select_provider"
    assert schema["understanding"]["items"]["fallback_provider_ids"]["_special"] == "select_providers"
    assert schema["understanding"]["items"]["stt_provider_id"]["_special"] == "select_provider_stt"
    assert "gemini-3.8-flash" not in schema_path.read_text(encoding="utf-8")
    assert schema["reactive"]["items"]["request_timeout_s"]["default"] == 45
    assert schema["understanding"]["items"]["max_output_tokens"]["default"] == 4096
    assert schema["understanding"]["items"]["understanding_timeout_s"]["default"] == 45
    assert schema["understanding"]["items"]["stream_native_video"]["default"] is True
    assert schema["understanding"]["items"]["stream_chunk_idle_timeout_s"]["default"] == 15
    assert ReactiveConfig.from_plugin_config({}).request_timeout_s == 45.0
    assert schema["proactive"]["items"]["auto_browse_enabled"]["default"] is False
    assert schema["proactive"]["items"]["qq_share_mode"]["default"] == "message_only"
    assert schema["proactive"]["items"]["douyin_share_mode"]["default"] == "off"
    assert schema["browser"]["items"]["channel"]["default"] == "msedge"
    assert schema["browser"]["items"]["headless"]["default"] is False
    assert schema["companion"]["items"]["source_owner"]["default"] == "douyin.video"
    assert schema["companion"]["items"]["contact_purpose"]["default"] == "chat"

    meta_text = meta_path.read_text(encoding="utf-8")
    assert "name: astrbot_plugin_douyin_watch" in meta_text
    assert "version: 0.2.1" in meta_text
    assert 'astrbot_version: ">=4.27.2"' in meta_text
    main_text = (PLUGIN_ROOT / "main.py").read_text(encoding="utf-8")
    assert 'PLUGIN_VERSION = "0.2.1"' in main_text
