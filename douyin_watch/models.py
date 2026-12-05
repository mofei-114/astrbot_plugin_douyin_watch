"""Core data models and configuration for astrbot_plugin_douyin_watch."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

MediaType = Literal["video", "note"]
MediaHint = Literal["video", "note", "unknown"]
ConfidenceLevel = Literal["high", "medium", "low", "metadata_only"]
AnalysisDepth = Literal["lean", "standard", "deep"]
VideoState = Literal["discovered", "watched", "shared", "skipped", "failed"]

VALID_VIDEO_STATES: frozenset[str] = frozenset(
    ("discovered", "watched", "shared", "skipped", "failed")
)
VALID_ANALYSIS_DEPTHS: frozenset[str] = frozenset(("lean", "standard", "deep"))


@dataclass(slots=True)
class DouyinRef:
    """Normalized reference to a Douyin video or photo-carousel note."""

    raw_url: str
    aweme_id: str | None = None
    media_hint: MediaHint = "unknown"
    source: str = "text"
    title_hint: str = ""

    @property
    def is_short_link(self) -> bool:
        return self.aweme_id is None and bool(self.raw_url)

    @property
    def canonical_key(self) -> str:
        if self.aweme_id:
            return f"aweme:{self.aweme_id}"
        return f"url:{self.raw_url.strip().rstrip('/')}"

    @property
    def canonical_url(self) -> str:
        if self.aweme_id:
            kind = "note" if self.media_hint == "note" else "video"
            return f"https://www.douyin.com/{kind}/{self.aweme_id}"
        return self.raw_url

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DouyinRef:
        hint = str(data.get("media_hint", "unknown"))
        if hint not in ("video", "note", "unknown"):
            hint = "unknown"
        return cls(
            raw_url=str(data.get("raw_url", "")),
            aweme_id=str(data["aweme_id"]) if data.get("aweme_id") else None,
            media_hint=hint,  # type: ignore[arg-type]
            source=str(data.get("source", "text")),
            title_hint=str(data.get("title_hint", "")),
        )


@dataclass(slots=True)
class DouyinAuthor:
    """Douyin creator metadata."""

    uid: str = ""
    sec_uid: str = ""
    nickname: str = ""
    unique_id: str = ""
    signature: str = ""
    avatar_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> DouyinAuthor:
        if not data:
            return cls()
        return cls(
            uid=str(data.get("uid", "")),
            sec_uid=str(data.get("sec_uid", "")),
            nickname=str(data.get("nickname", "")),
            unique_id=str(data.get("unique_id", "")),
            signature=str(data.get("signature", "")),
            avatar_url=str(data.get("avatar_url", "")),
        )


@dataclass(slots=True)
class DouyinStats:
    """Engagement metrics for a Douyin work."""

    digg_count: int = 0
    comment_count: int = 0
    share_count: int = 0
    collect_count: int = 0
    play_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> DouyinStats:
        if not data:
            return cls()
        return cls(
            digg_count=_safe_int(data.get("digg_count")),
            comment_count=_safe_int(data.get("comment_count")),
            share_count=_safe_int(data.get("share_count")),
            collect_count=_safe_int(data.get("collect_count")),
            play_count=_safe_int(data.get("play_count")),
        )


@dataclass(slots=True)
class DouyinComment:
    """Single top-level comment on a Douyin work."""

    cid: str
    text: str
    author_name: str = ""
    digg_count: int = 0
    create_time: int = 0
    ip_label: str = ""
    reply_comment_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DouyinComment:
        return cls(
            cid=str(data.get("cid", "")),
            text=str(data.get("text", "")),
            author_name=str(data.get("author_name", "")),
            digg_count=_safe_int(data.get("digg_count")),
            create_time=_safe_int(data.get("create_time")),
            ip_label=str(data.get("ip_label", "")),
            reply_comment_total=_safe_int(data.get("reply_comment_total")),
        )


@dataclass(slots=True)
class DouyinMedia:
    """Resolved Douyin video or photo-carousel note with media URLs and metadata."""

    aweme_id: str
    media_type: MediaType = "video"
    desc: str = ""
    caption: str = ""
    share_url: str = ""
    create_time: int = 0
    duration_ms: int = 0
    author: DouyinAuthor = field(default_factory=DouyinAuthor)
    stats: DouyinStats = field(default_factory=DouyinStats)
    tags: list[str] = field(default_factory=list)
    video_tags: list[str] = field(default_factory=list)
    music_title: str = ""
    music_author: str = ""
    cover_url: str = ""
    play_urls: list[str] = field(default_factory=list)
    play_urls_lowbr: list[str] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)
    live_photo_urls: list[str] = field(default_factory=list)
    chapters: list[dict[str, Any]] = field(default_factory=list)
    comments: list[DouyinComment] = field(default_factory=list)
    transport_source: str = "http_fast"

    @property
    def duration_s(self) -> float:
        return max(0.0, self.duration_ms / 1000.0)

    @property
    def canonical_url(self) -> str:
        if self.share_url:
            return self.share_url
        kind = "note" if self.media_type == "note" else "video"
        return f"https://www.douyin.com/{kind}/{self.aweme_id}"

    @property
    def display_title(self) -> str:
        return (self.desc or self.caption or "").strip()

    def preferred_download_urls(self, *, prefer_lowbr: bool = True) -> list[str]:
        """Return deduplicated MP4 URLs ordered by bitrate preference."""
        ordered = (
            [*self.play_urls_lowbr, *self.play_urls]
            if prefer_lowbr
            else [*self.play_urls, *self.play_urls_lowbr]
        )
        seen: set[str] = set()
        result: list[str] = []
        for url in ordered:
            cleaned = url.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
        return result

    def all_tags(self) -> list[str]:
        seen: set[str] = set()
        merged: list[str] = []
        for tag in (*self.tags, *self.video_tags):
            cleaned = tag.strip().lstrip("#")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                merged.append(cleaned)
        return merged

    def to_dict(self) -> dict[str, Any]:
        return {
            "aweme_id": self.aweme_id,
            "media_type": self.media_type,
            "desc": self.desc,
            "caption": self.caption,
            "share_url": self.share_url,
            "create_time": self.create_time,
            "duration_ms": self.duration_ms,
            "author": self.author.to_dict(),
            "stats": self.stats.to_dict(),
            "tags": list(self.tags),
            "video_tags": list(self.video_tags),
            "music_title": self.music_title,
            "music_author": self.music_author,
            "cover_url": self.cover_url,
            "play_urls": list(self.play_urls),
            "play_urls_lowbr": list(self.play_urls_lowbr),
            "image_urls": list(self.image_urls),
            "live_photo_urls": list(self.live_photo_urls),
            "chapters": list(self.chapters),
            "comments": [c.to_dict() for c in self.comments],
            "transport_source": self.transport_source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DouyinMedia:
        media_type: MediaType = "note" if data.get("media_type") == "note" else "video"
        raw_comments = data.get("comments") or []
        return cls(
            aweme_id=str(data.get("aweme_id", "")),
            media_type=media_type,
            desc=str(data.get("desc", "")),
            caption=str(data.get("caption", "")),
            share_url=str(data.get("share_url", "")),
            create_time=_safe_int(data.get("create_time")),
            duration_ms=_safe_int(data.get("duration_ms")),
            author=DouyinAuthor.from_dict(data.get("author")),
            stats=DouyinStats.from_dict(data.get("stats")),
            tags=_safe_str_list(data.get("tags")),
            video_tags=_safe_str_list(data.get("video_tags")),
            music_title=str(data.get("music_title", "")),
            music_author=str(data.get("music_author", "")),
            cover_url=str(data.get("cover_url", "")),
            play_urls=_safe_str_list(data.get("play_urls")),
            play_urls_lowbr=_safe_str_list(data.get("play_urls_lowbr")),
            image_urls=_safe_str_list(data.get("image_urls")),
            live_photo_urls=_safe_str_list(data.get("live_photo_urls")),
            chapters=list(data.get("chapters") or []),
            comments=[
                DouyinComment.from_dict(c)
                for c in raw_comments
                if isinstance(c, Mapping)
            ],
            transport_source=str(data.get("transport_source", "http_fast")),
        )


@dataclass(slots=True)
class VideoDigest:
    """Grounded multimodal understanding digest of a Douyin video or note."""

    aweme_id: str
    media_type: MediaType = "video"
    title_or_desc: str = ""
    author_name: str = ""
    share_url: str = ""
    duration_s: float = 0.0
    summary: str = ""
    visual_highlights: list[str] = field(default_factory=list)
    spoken_points: list[str] = field(default_factory=list)
    mood_and_bgm: str = ""
    notable_comments: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    confidence: ConfidenceLevel = "medium"
    mode_used: str = "metadata_only"
    analysis_depth: AnalysisDepth = "standard"
    provider_id: str = ""
    tokens_est: int = 0
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VideoDigest:
        media_type: MediaType = "note" if data.get("media_type") == "note" else "video"
        confidence = str(data.get("confidence", "medium"))
        if confidence not in ("high", "medium", "low", "metadata_only"):
            confidence = "medium"
        depth = str(data.get("analysis_depth", "standard"))
        if depth not in VALID_ANALYSIS_DEPTHS:
            depth = "standard"
        return cls(
            aweme_id=str(data.get("aweme_id", "")),
            media_type=media_type,
            title_or_desc=str(data.get("title_or_desc", "")),
            author_name=str(data.get("author_name", "")),
            share_url=str(data.get("share_url", "")),
            duration_s=_safe_float(data.get("duration_s")),
            summary=str(data.get("summary", "")),
            visual_highlights=_safe_str_list(data.get("visual_highlights")),
            spoken_points=_safe_str_list(data.get("spoken_points")),
            mood_and_bgm=str(data.get("mood_and_bgm", "")),
            notable_comments=_safe_str_list(data.get("notable_comments")),
            tags=_safe_str_list(data.get("tags")),
            confidence=confidence,  # type: ignore[arg-type]
            mode_used=str(data.get("mode_used", "metadata_only")),
            analysis_depth=depth,  # type: ignore[arg-type]
            provider_id=str(data.get("provider_id", "")),
            tokens_est=_safe_int(data.get("tokens_est")),
            created_at=_safe_float(data.get("created_at"), default=time.time()),
        )

    @classmethod
    def from_json(cls, raw: str) -> VideoDigest:
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError("VideoDigest JSON must decode to a JSON object")
        return cls.from_dict(parsed)

    def to_prompt_block(self, *, max_chars: int = 1800) -> str:
        """Render a concise, grounded Chinese context block for LLM/companion use."""
        kind_label = "抖音图文" if self.media_type == "note" else "抖音视频"
        lines: list[str] = [f"【{kind_label}内容解读】"]
        meta_parts: list[str] = []
        if self.author_name:
            meta_parts.append(f"作者：{self.author_name}")
        if self.media_type == "video" and self.duration_s > 0:
            meta_parts.append(f"时长：{self.duration_s:.1f}秒")
        meta_parts.append(f"ID：{self.aweme_id}")
        meta_parts.append(f"解读方式：{self.mode_used}（可信度：{self.confidence}）")
        lines.append(" | ".join(meta_parts))
        if self.title_or_desc:
            lines.append(f"文案：{self.title_or_desc}")
        if self.summary:
            lines.append(f"核心内容：{self.summary}")
        if self.visual_highlights:
            lines.append("画面亮点：")
            for item in self.visual_highlights[:6]:
                lines.append(f"- {item}")
        if self.spoken_points:
            lines.append("口播/台词要点：")
            for item in self.spoken_points[:6]:
                lines.append(f"- {item}")
        if self.mood_and_bgm:
            lines.append(f"氛围与BGM：{self.mood_and_bgm}")
        if self.notable_comments:
            lines.append("热门评论风向：")
            for item in self.notable_comments[:5]:
                lines.append(f"- {item}")
        if self.tags:
            lines.append("标签：" + " ".join(f"#{t.lstrip('#')}" for t in self.tags[:8]))
        if self.confidence == "metadata_only":
            lines.append("（注：本次仅获取到文案/音乐/评论等元信息，未能查看实际画面，请勿编造未看到的画面细节。）")
        text = "\n".join(lines).strip()
        if max_chars > 0 and len(text) > max_chars:
            return text[: max_chars - 1].rstrip() + "…"
        return text


@dataclass(slots=True)
class BrowseCandidate:
    """Candidate Douyin item discovered from feed, search, or hot topics."""

    aweme_id: str
    media_type: MediaType = "video"
    desc: str = ""
    author_name: str = ""
    duration_s: float = 0.0
    cover_url: str = ""
    share_url: str = ""
    stats: DouyinStats = field(default_factory=DouyinStats)
    tags: list[str] = field(default_factory=list)
    source_channel: str = "feed"
    keyword: str = ""
    triage_score: float = 0.0
    media: DouyinMedia | None = None

    @classmethod
    def from_media(
        cls,
        media: DouyinMedia,
        *,
        source_channel: str = "feed",
        keyword: str = "",
        triage_score: float = 0.0,
    ) -> BrowseCandidate:
        return cls(
            aweme_id=media.aweme_id,
            media_type=media.media_type,
            desc=media.display_title,
            author_name=media.author.nickname,
            duration_s=media.duration_s,
            cover_url=media.cover_url,
            share_url=media.canonical_url,
            stats=media.stats,
            tags=media.all_tags(),
            source_channel=source_channel,
            keyword=keyword,
            triage_score=triage_score,
            media=media,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "aweme_id": self.aweme_id,
            "media_type": self.media_type,
            "desc": self.desc,
            "author_name": self.author_name,
            "duration_s": self.duration_s,
            "cover_url": self.cover_url,
            "share_url": self.share_url,
            "stats": self.stats.to_dict(),
            "tags": list(self.tags),
            "source_channel": self.source_channel,
            "keyword": self.keyword,
            "triage_score": self.triage_score,
            "media": self.media.to_dict() if self.media is not None else None,
        }


@dataclass(slots=True)
class HotTopic:
    """Live Douyin trending hot-search topic (note: group_id is NOT an aweme_id)."""

    word: str
    hot_value: int = 0
    position: int = 0
    sentence_id: str = ""
    group_id: str = ""
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class HealthStatus:
    """Health check result for a subsystem or transport."""

    ok: bool
    component: str
    message: str = ""
    latency_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DmQuotedRef:
    """Quoted/replied message metadata inside a Douyin DM MessageBody (field 18)."""

    server_id: int = 0
    text: str = ""
    nickname: str = ""
    sec_uid: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DmMessage:
    """Decoded inbound or outbound Douyin DM message from imapi get_by_conversation."""

    server_id: int
    conv_id: str
    sender_uid: str
    sender_nickname: str = ""
    sender_sec_uid: str = ""
    created_at_ms: int = 0
    type_code: int = 0
    awe_type: int = 0
    text: str = ""
    shared_aweme_id: str = ""
    shared_media_hint: MediaHint = "unknown"
    shared_title: str = ""
    shared_author: str = ""
    image_bytes_list: list[tuple[bytes, str]] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    encrypted_image_specs: list[dict[str, Any]] = field(default_factory=list)
    voice_url: str = ""
    voice_duration_ms: int = 0
    quoted: DmQuotedRef | None = None
    raw_content_json: dict[str, Any] = field(default_factory=dict)

    @property
    def shared_canonical_url(self) -> str:
        if not self.shared_aweme_id:
            return ""
        kind = "note" if self.shared_media_hint == "note" else "video"
        return f"https://www.douyin.com/{kind}/{self.shared_aweme_id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "server_id": self.server_id,
            "conv_id": self.conv_id,
            "sender_uid": self.sender_uid,
            "sender_nickname": self.sender_nickname,
            "sender_sec_uid": self.sender_sec_uid,
            "created_at_ms": self.created_at_ms,
            "type_code": self.type_code,
            "awe_type": self.awe_type,
            "text": self.text,
            "shared_aweme_id": self.shared_aweme_id,
            "shared_media_hint": self.shared_media_hint,
            "shared_title": self.shared_title,
            "shared_author": self.shared_author,
            "image_count": len(self.image_bytes_list) or len(self.image_paths),
            "image_paths": list(self.image_paths),
            "voice_url": self.voice_url,
            "voice_duration_ms": self.voice_duration_ms,
            "quoted": self.quoted.to_dict() if self.quoted is not None else None,
            "raw_content_json": dict(self.raw_content_json),
        }


@dataclass(slots=True)
class DmShareCardResult:
    """Outcome of attempting native hover-share of a Douyin video card in DM."""

    ok: bool
    aweme_id: str
    target_friend: str = ""
    mode: str = "card"
    error: str = ""
    fallback_recommended: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class DmLoginResult:
    """Outcome of QR capture, QR scan wait, or cookie import for Douyin DM login."""

    ok: bool
    self_uid: str = ""
    self_nickname: str = ""
    reason: str = ""
    qr_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WatchConfig:
    """Runtime configuration for core Douyin extraction, storage, and understanding."""

    analysis_depth: AnalysisDepth = "standard"
    enable_native_video: bool = True
    enable_native_audio: bool = True
    frames_target: int = 0
    frame_max_edge: int = 0
    native_video_max_duration_s: float = 120.0
    native_video_target_bytes: int = 9_500_000
    max_download_bytes: int = 25_000_000
    max_video_duration_s: float = 300.0
    max_note_images: int = 6
    comment_count: int = 8
    http_timeout_s: float = 15.0
    download_timeout_s: float = 45.0
    prefer_lowbr: bool = True
    browser_enabled: bool = True
    browser_headless: bool = False
    browser_channel: str = "msedge"
    browser_user_data_dir: str = ""
    browser_idle_close_s: float = 180.0
    browser_max_runs_before_restart: int = 20
    browser_nav_timeout_s: float = 25.0
    browser_xhr_wait_s: float = 12.0
    provider_id: str = ""
    native_video_provider_id: str = ""
    fallback_provider_ids: list[str] = field(default_factory=list)
    stt_provider_id: str = ""
    use_stt_fallback: bool = True
    max_output_tokens: int = 4096
    llm_timeout_s: float = 60.0
    stream_native_video: bool = True
    stream_chunk_idle_timeout_s: float = 15.0
    digest_cache_ttl_s: int = 86_400
    url_debounce_ttl_s: float = 15.0
    daily_watch_soft_cap: int = 20
    daily_watch_hard_cap: int = 40
    daily_share_cap: int = 5
    daily_token_soft_cap: int = 120_000
    daily_token_hard_cap: int = 250_000
    circuit_breaker_cooldown_s: int = 3_600
    temp_dir: str = ""
    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    # Phase 2: SharedBrowserManager & Douyin DM settings (100% backward-compatible defaults)
    dm_watched_conversations: tuple[str, ...] = ()
    dm_active_poll_seconds: float = 4.0
    dm_idle_poll_seconds: float = 18.0
    dm_burst_merge_seconds: float = 1.0
    dm_inter_bubble_delay_min_s: float = 1.2
    dm_inter_bubble_delay_max_s: float = 2.8
    dm_daily_recycle_hour: int = 4
    dm_max_rss_mb: int = 750
    dm_login_timeout_s: int = 180
    dm_share_friend_name: str = ""
    dm_card_fallback_to_link: bool = True

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | None) -> WatchConfig:
        if not cfg:
            return cls()
        defaults = cls()

        # Support both flat mappings and nested AstrBot _conf_schema.json sections.
        flat: dict[str, Any] = dict(cfg)
        reactive = cfg.get("reactive") if isinstance(cfg.get("reactive"), Mapping) else {}
        extract = cfg.get("extract") if isinstance(cfg.get("extract"), Mapping) else {}
        understanding = (
            cfg.get("understanding")
            if isinstance(cfg.get("understanding"), Mapping)
            else {}
        )
        browser = cfg.get("browser") if isinstance(cfg.get("browser"), Mapping) else {}
        proactive = (
            cfg.get("proactive") if isinstance(cfg.get("proactive"), Mapping) else {}
        )
        policy = cfg.get("policy") if isinstance(cfg.get("policy"), Mapping) else {}
        dm = cfg.get("dm") if isinstance(cfg.get("dm"), Mapping) else {}

        if "cache_ttl_hours" in reactive and "digest_cache_ttl_s" not in flat:
            flat["digest_cache_ttl_s"] = int(
                _safe_float(reactive.get("cache_ttl_hours"), 24.0) * 3600
            )
        if "prefer_lowbr" in extract and "prefer_lowbr" not in flat:
            flat["prefer_lowbr"] = extract["prefer_lowbr"]
        if "max_video_bytes_mb" in extract and "max_download_bytes" not in flat:
            flat["max_download_bytes"] = int(
                _safe_float(extract.get("max_video_bytes_mb"), 25.0) * 1_000_000
            )
        if "max_duration_s" in extract:
            if "native_video_max_duration_s" not in flat:
                flat["native_video_max_duration_s"] = extract["max_duration_s"]
        if "analysis_depth" in extract and "analysis_depth" not in flat:
            flat["analysis_depth"] = extract["analysis_depth"]
        if "frames_target" in extract and "frames_target" not in flat:
            flat["frames_target"] = extract["frames_target"]
        if "frame_max_edge" in extract and "frame_max_edge" not in flat:
            flat["frame_max_edge"] = extract["frame_max_edge"]
        if "max_note_images" in extract and "max_note_images" not in flat:
            flat["max_note_images"] = extract["max_note_images"]
        if "comments_count" in extract and "comment_count" not in flat:
            flat["comment_count"] = extract["comments_count"]
        if "vision_provider_id" in understanding and "provider_id" not in flat:
            flat["provider_id"] = understanding["vision_provider_id"]
        if (
            "fallback_provider_ids" in understanding
            and "fallback_provider_ids" not in flat
        ):
            flat["fallback_provider_ids"] = understanding["fallback_provider_ids"]
        if "try_native_video" in understanding and "enable_native_video" not in flat:
            flat["enable_native_video"] = understanding["try_native_video"]
        if "try_native_audio" in understanding and "enable_native_audio" not in flat:
            flat["enable_native_audio"] = understanding["try_native_audio"]
        if "try_native_audio" in flat and "enable_native_audio" not in flat:
            flat["enable_native_audio"] = flat["try_native_audio"]
        if "stt_provider_id" in understanding and "stt_provider_id" not in flat:
            flat["stt_provider_id"] = understanding["stt_provider_id"]
        if "max_output_tokens" in understanding and "max_output_tokens" not in flat:
            flat["max_output_tokens"] = understanding["max_output_tokens"]
        if "understanding_timeout_s" in understanding and "llm_timeout_s" not in flat:
            flat["llm_timeout_s"] = understanding["understanding_timeout_s"]
        if (
            "stream_native_video" in understanding
            and "stream_native_video" not in flat
        ):
            flat["stream_native_video"] = understanding["stream_native_video"]
        if (
            "stream_chunk_idle_timeout_s" in understanding
            and "stream_chunk_idle_timeout_s" not in flat
        ):
            flat["stream_chunk_idle_timeout_s"] = understanding[
                "stream_chunk_idle_timeout_s"
            ]
        if "enable_browser_fallback" in browser and "browser_enabled" not in flat:
            flat["browser_enabled"] = browser["enable_browser_fallback"]
        if "channel" in browser and "browser_channel" not in flat:
            flat["browser_channel"] = browser["channel"]
        if "headless" in browser and "browser_headless" not in flat:
            flat["browser_headless"] = browser["headless"]
        if "idle_close_seconds" in browser and "browser_idle_close_s" not in flat:
            flat["browser_idle_close_s"] = browser["idle_close_seconds"]
        if (
            "max_runs_before_recycle" in browser
            and "browser_max_runs_before_restart" not in flat
        ):
            flat["browser_max_runs_before_restart"] = browser["max_runs_before_recycle"]
        if "page_timeout_s" in browser and "browser_nav_timeout_s" not in flat:
            flat["browser_nav_timeout_s"] = browser["page_timeout_s"]
        if "daily_share_limit" in proactive and "daily_share_cap" not in flat:
            flat["daily_share_cap"] = proactive["daily_share_limit"]
        if "daily_watch_limit" in proactive and "daily_watch_hard_cap" not in flat:
            flat["daily_watch_hard_cap"] = proactive["daily_watch_limit"]
        if (
            "douyin_target_friend_name" in proactive
            and "dm_share_friend_name" not in flat
        ):
            flat["dm_share_friend_name"] = proactive["douyin_target_friend_name"]
        if (
            "douyin_card_fallback_to_link" in proactive
            and "dm_card_fallback_to_link" not in flat
        ):
            flat["dm_card_fallback_to_link"] = proactive["douyin_card_fallback_to_link"]
        if (
            "captcha_cooldown_minutes" in policy
            and "circuit_breaker_cooldown_s" not in flat
        ):
            flat["circuit_breaker_cooldown_s"] = int(
                _safe_float(policy.get("captcha_cooldown_minutes"), 60.0) * 60
            )
        if "watched_conversations" in dm and "dm_watched_conversations" not in flat:
            flat["dm_watched_conversations"] = dm["watched_conversations"]
        if "active_poll_seconds" in dm and "dm_active_poll_seconds" not in flat:
            flat["dm_active_poll_seconds"] = dm["active_poll_seconds"]
        if "idle_poll_seconds" in dm and "dm_idle_poll_seconds" not in flat:
            flat["dm_idle_poll_seconds"] = dm["idle_poll_seconds"]
        if "burst_merge_seconds" in dm and "dm_burst_merge_seconds" not in flat:
            flat["dm_burst_merge_seconds"] = dm["burst_merge_seconds"]
        if (
            "inter_bubble_delay_min_s" in dm
            and "dm_inter_bubble_delay_min_s" not in flat
        ):
            flat["dm_inter_bubble_delay_min_s"] = dm["inter_bubble_delay_min_s"]
        if (
            "inter_bubble_delay_max_s" in dm
            and "dm_inter_bubble_delay_max_s" not in flat
        ):
            flat["dm_inter_bubble_delay_max_s"] = dm["inter_bubble_delay_max_s"]
        if "daily_recycle_hour" in dm and "dm_daily_recycle_hour" not in flat:
            flat["dm_daily_recycle_hour"] = dm["daily_recycle_hour"]
        if "max_rss_mb" in dm and "dm_max_rss_mb" not in flat:
            flat["dm_max_rss_mb"] = dm["max_rss_mb"]
        if "login_timeout_s" in dm and "dm_login_timeout_s" not in flat:
            flat["dm_login_timeout_s"] = dm["login_timeout_s"]
        if "share_friend_name" in dm and "dm_share_friend_name" not in flat:
            flat["dm_share_friend_name"] = dm["share_friend_name"]
        if "card_fallback_to_link" in dm and "dm_card_fallback_to_link" not in flat:
            flat["dm_card_fallback_to_link"] = dm["card_fallback_to_link"]

        cfg = flat
        depth = str(cfg.get("analysis_depth", defaults.analysis_depth)).strip().lower()
        if depth not in VALID_ANALYSIS_DEPTHS:
            depth = defaults.analysis_depth
        raw_fallbacks = cfg.get("fallback_provider_ids", defaults.fallback_provider_ids)
        if isinstance(raw_fallbacks, str):
            fallbacks = [p.strip() for p in raw_fallbacks.split(",") if p.strip()]
        else:
            fallbacks = _safe_str_list(raw_fallbacks)
        raw_watched = cfg.get(
            "dm_watched_conversations", defaults.dm_watched_conversations
        )
        if isinstance(raw_watched, str):
            watched_convs = tuple(
                p.strip() for p in raw_watched.split(",") if p.strip()
            )
        else:
            watched_convs = tuple(_safe_str_list(raw_watched))
        bubble_min = max(
            0.0,
            _safe_float(
                cfg.get("dm_inter_bubble_delay_min_s"),
                defaults.dm_inter_bubble_delay_min_s,
            ),
        )
        bubble_max = max(
            bubble_min,
            _safe_float(
                cfg.get("dm_inter_bubble_delay_max_s"),
                defaults.dm_inter_bubble_delay_max_s,
            ),
        )
        return cls(
            analysis_depth=depth,  # type: ignore[arg-type]
            enable_native_video=_safe_bool(
                cfg.get("enable_native_video"), defaults.enable_native_video
            ),
            enable_native_audio=_safe_bool(
                cfg.get("enable_native_audio"), defaults.enable_native_audio
            ),
            frames_target=max(
                0,
                _safe_int(cfg.get("frames_target"), defaults.frames_target),
            ),
            frame_max_edge=max(
                0,
                _safe_int(cfg.get("frame_max_edge"), defaults.frame_max_edge),
            ),
            native_video_max_duration_s=_safe_float(
                cfg.get("native_video_max_duration_s"),
                defaults.native_video_max_duration_s,
            ),
            native_video_target_bytes=_safe_int(
                cfg.get("native_video_target_bytes"), defaults.native_video_target_bytes
            ),
            max_download_bytes=_safe_int(
                cfg.get("max_download_bytes"), defaults.max_download_bytes
            ),
            max_video_duration_s=_safe_float(
                cfg.get("max_video_duration_s"), defaults.max_video_duration_s
            ),
            max_note_images=_safe_int(
                cfg.get("max_note_images"), defaults.max_note_images
            ),
            comment_count=_safe_int(cfg.get("comment_count"), defaults.comment_count),
            http_timeout_s=_safe_float(
                cfg.get("http_timeout_s"), defaults.http_timeout_s
            ),
            download_timeout_s=_safe_float(
                cfg.get("download_timeout_s"), defaults.download_timeout_s
            ),
            prefer_lowbr=_safe_bool(cfg.get("prefer_lowbr"), defaults.prefer_lowbr),
            browser_enabled=_safe_bool(
                cfg.get("browser_enabled"), defaults.browser_enabled
            ),
            browser_headless=_safe_bool(
                cfg.get("browser_headless"), defaults.browser_headless
            ),
            browser_channel=str(
                cfg.get("browser_channel", defaults.browser_channel) or "msedge"
            ),
            browser_user_data_dir=str(
                cfg.get("browser_user_data_dir", defaults.browser_user_data_dir) or ""
            ),
            browser_idle_close_s=_safe_float(
                cfg.get("browser_idle_close_s"), defaults.browser_idle_close_s
            ),
            browser_max_runs_before_restart=max(
                1,
                _safe_int(
                    cfg.get("browser_max_runs_before_restart"),
                    defaults.browser_max_runs_before_restart,
                ),
            ),
            browser_nav_timeout_s=_safe_float(
                cfg.get("browser_nav_timeout_s"), defaults.browser_nav_timeout_s
            ),
            browser_xhr_wait_s=_safe_float(
                cfg.get("browser_xhr_wait_s"), defaults.browser_xhr_wait_s
            ),
            provider_id=str(
                cfg.get("provider_id")
                or cfg.get("vision_provider_id")
                or defaults.provider_id
            ).strip(),
            native_video_provider_id=str(
                cfg.get("native_video_provider_id", defaults.native_video_provider_id)
                or ""
            ).strip(),
            fallback_provider_ids=fallbacks,
            stt_provider_id=str(
                cfg.get("stt_provider_id", defaults.stt_provider_id) or ""
            ).strip(),
            use_stt_fallback=_safe_bool(
                cfg.get("use_stt_fallback"), defaults.use_stt_fallback
            ),
            max_output_tokens=max(
                2048,
                _safe_int(
                    cfg.get("max_output_tokens"), defaults.max_output_tokens
                ),
            ),
            llm_timeout_s=_safe_float(cfg.get("llm_timeout_s"), defaults.llm_timeout_s),
            stream_native_video=_safe_bool(
                cfg.get("stream_native_video"), defaults.stream_native_video
            ),
            stream_chunk_idle_timeout_s=max(
                2.0,
                _safe_float(
                    cfg.get("stream_chunk_idle_timeout_s"),
                    defaults.stream_chunk_idle_timeout_s,
                ),
            ),
            digest_cache_ttl_s=_safe_int(
                cfg.get("digest_cache_ttl_s"), defaults.digest_cache_ttl_s
            ),
            url_debounce_ttl_s=_safe_float(
                cfg.get("url_debounce_ttl_s"), defaults.url_debounce_ttl_s
            ),
            daily_watch_soft_cap=_safe_int(
                cfg.get("daily_watch_soft_cap"), defaults.daily_watch_soft_cap
            ),
            daily_watch_hard_cap=_safe_int(
                cfg.get("daily_watch_hard_cap"), defaults.daily_watch_hard_cap
            ),
            daily_share_cap=_safe_int(
                cfg.get("daily_share_cap"), defaults.daily_share_cap
            ),
            daily_token_soft_cap=_safe_int(
                cfg.get("daily_token_soft_cap"), defaults.daily_token_soft_cap
            ),
            daily_token_hard_cap=_safe_int(
                cfg.get("daily_token_hard_cap"), defaults.daily_token_hard_cap
            ),
            circuit_breaker_cooldown_s=_safe_int(
                cfg.get("circuit_breaker_cooldown_s"),
                defaults.circuit_breaker_cooldown_s,
            ),
            temp_dir=str(cfg.get("temp_dir", defaults.temp_dir) or "").strip(),
            ffmpeg_path=str(cfg.get("ffmpeg_path", defaults.ffmpeg_path) or "").strip(),
            ffprobe_path=str(
                cfg.get("ffprobe_path", defaults.ffprobe_path) or ""
            ).strip(),
            dm_watched_conversations=watched_convs,
            dm_active_poll_seconds=max(
                1.0,
                _safe_float(
                    cfg.get("dm_active_poll_seconds"),
                    defaults.dm_active_poll_seconds,
                ),
            ),
            dm_idle_poll_seconds=max(
                2.0,
                _safe_float(
                    cfg.get("dm_idle_poll_seconds"), defaults.dm_idle_poll_seconds
                ),
            ),
            dm_burst_merge_seconds=max(
                0.0,
                _safe_float(
                    cfg.get("dm_burst_merge_seconds"),
                    defaults.dm_burst_merge_seconds,
                ),
            ),
            dm_inter_bubble_delay_min_s=bubble_min,
            dm_inter_bubble_delay_max_s=bubble_max,
            dm_daily_recycle_hour=max(
                0,
                min(
                    23,
                    _safe_int(
                        cfg.get("dm_daily_recycle_hour"),
                        defaults.dm_daily_recycle_hour,
                    ),
                ),
            ),
            dm_max_rss_mb=max(
                256,
                _safe_int(cfg.get("dm_max_rss_mb"), defaults.dm_max_rss_mb),
            ),
            dm_login_timeout_s=max(
                30,
                _safe_int(
                    cfg.get("dm_login_timeout_s"), defaults.dm_login_timeout_s
                ),
            ),
            dm_share_friend_name=str(
                cfg.get("dm_share_friend_name", defaults.dm_share_friend_name) or ""
            ).strip(),
            dm_card_fallback_to_link=_safe_bool(
                cfg.get("dm_card_fallback_to_link"),
                defaults.dm_card_fallback_to_link,
            ),
        )


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def _safe_str_list(value: Any) -> list[str]:
    if not value or isinstance(value, (str, bytes)):
        return []
    result: list[str] = []
    for item in value:
        if item is not None:
            text = str(item).strip()
            if text:
                result.append(text)
    return result
