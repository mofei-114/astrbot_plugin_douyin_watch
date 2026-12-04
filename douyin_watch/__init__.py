"""Core package for astrbot_plugin_douyin_watch."""

from .models import (
    VALID_ANALYSIS_DEPTHS,
    VALID_VIDEO_STATES,
    BrowseCandidate,
    DouyinAuthor,
    DouyinComment,
    DouyinMedia,
    DouyinRef,
    DouyinStats,
    HealthStatus,
    HotTopic,
    VideoDigest,
    WatchConfig,
)
from .store import (
    MAX_RETRY_ATTEMPTS,
    RETRY_BACKOFF_SECONDS,
    BudgetStatus,
    WatchStore,
    make_content_hash,
)
from .url_parser import (
    UrlDebounceCache,
    extract_douyin_refs_from_event,
    extract_douyin_refs_from_json_card,
    extract_douyin_refs_from_text,
    is_valid_aweme_id,
    parse_douyin_url,
)

__all__ = [
    "BrowseCandidate",
    "BudgetStatus",
    "DouyinAuthor",
    "DouyinComment",
    "DouyinMedia",
    "DouyinRef",
    "DouyinStats",
    "HealthStatus",
    "HotTopic",
    "MAX_RETRY_ATTEMPTS",
    "RETRY_BACKOFF_SECONDS",
    "UrlDebounceCache",
    "VALID_ANALYSIS_DEPTHS",
    "VALID_VIDEO_STATES",
    "VideoDigest",
    "WatchConfig",
    "WatchStore",
    "extract_douyin_refs_from_event",
    "extract_douyin_refs_from_json_card",
    "extract_douyin_refs_from_text",
    "is_valid_aweme_id",
    "make_content_hash",
    "parse_douyin_url",
]
