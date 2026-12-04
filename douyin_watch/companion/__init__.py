"""Companion integration package (bridge, reactive hook, proactive orchestrator)."""

from .bridge import (
    PRIVATE_COMPANION_MAIN_MODULE,
    PRIVATE_COMPANION_STAR_NAME,
    VALID_COMPANION_PURPOSES,
    CompanionBridge,
    CompanionBridgeConfig,
    DouyinExtensionAPI,
    ShareOutcome,
    ShareTargetOutcome,
    build_share_payload_and_summary,
    redact_identifier,
)
from .proactive import (
    BrowseRunResult,
    ProactiveBrowseOrchestrator,
    ProactiveConfig,
    score_browse_candidate,
)
from .reactive import (
    CIRCUIT_BROWSER_CAPTCHA,
    CIRCUIT_BROWSER_LOGIN_WALL,
    DouyinWatchService,
    ReactiveConfig,
    ThumbnailLruCache,
    WatchResult,
    build_reactive_override_block,
)

__all__ = [
    "BrowseRunResult",
    "CIRCUIT_BROWSER_CAPTCHA",
    "CIRCUIT_BROWSER_LOGIN_WALL",
    "CompanionBridge",
    "CompanionBridgeConfig",
    "DouyinExtensionAPI",
    "DouyinWatchService",
    "PRIVATE_COMPANION_MAIN_MODULE",
    "PRIVATE_COMPANION_STAR_NAME",
    "ProactiveBrowseOrchestrator",
    "ProactiveConfig",
    "ReactiveConfig",
    "ShareOutcome",
    "ShareTargetOutcome",
    "ThumbnailLruCache",
    "VALID_COMPANION_PURPOSES",
    "WatchResult",
    "build_reactive_override_block",
    "build_share_payload_and_summary",
    "redact_identifier",
    "score_browse_candidate",
]
