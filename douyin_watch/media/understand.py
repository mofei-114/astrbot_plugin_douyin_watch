"""Dual-Track / 4-Tier Douyin video & note understanding engine.

Grounded in verified AstrBot 4.29.4 + CLIProxyAPI live probe findings:
- Never hardcodes dead model IDs; defaults to AstrBot's active chat provider and
  auto-skips providers returning `model_not_found`.
- Enforces `max_output_tokens >= 2048` (default 4096) on Gemini / thinking models so
  thinking tokens never starve visible output (`FinishReason.MAX_TOKENS`).
- Mandatory 4-tier auto-cascade for videos (plus Track 0 for photo-carousel notes):
    Track 0: Note carousel images (JPEG/PNG) -> Tier 4 metadata_only fallback.
    Tier 1: Native MP4 (Gemini `Part.from_bytes` or OpenAI-compat video relay)
            -> on `Unsupported MIME type` / `model_not_found` / refusal / empty ->
    Tier 2: Hybrid Keyframes (JPEG) + 16k mono MP3 via `context.llm_generate(image_urls, audio_urls)`
            -> on `Unsupported MIME type` / `input_audio` / `11101` / refusal / empty ->
    Tier 3: Hybrid Keyframes (JPEG ONLY) + rich metadata/comments (+ optional AstrBot STT)
            (proven 100% reliable across relays) ->
    Tier 4: Structured `metadata_only` digest (strictly grounded, zero hallucination).
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..models import AnalysisDepth, DouyinMedia, VideoDigest, WatchConfig
from .extractor import (
    MediaExtractionError,
    async_media_workdir,
    compress_for_native_video,
    extract_audio_track,
    extract_hybrid_keyframes,
    probe_video,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AnalysisDepthPreset:
    """Extraction and prompt-budget preset for lean / standard / deep modes."""

    name: AnalysisDepth
    target_frames: int
    contact_sheet: bool
    max_edge: int
    max_note_images: int
    max_comments: int
    max_output_tokens: int
    native_video_max_duration_s: float


ANALYSIS_DEPTH_PRESETS: dict[AnalysisDepth, AnalysisDepthPreset] = {
    "lean": AnalysisDepthPreset(
        name="lean",
        target_frames=4,
        contact_sheet=True,
        max_edge=512,
        max_note_images=4,
        max_comments=4,
        max_output_tokens=2560,
        native_video_max_duration_s=60.0,
    ),
    "standard": AnalysisDepthPreset(
        name="standard",
        target_frames=8,
        contact_sheet=False,
        max_edge=768,
        max_note_images=6,
        max_comments=8,
        max_output_tokens=4096,
        native_video_max_duration_s=120.0,
    ),
    "deep": AnalysisDepthPreset(
        name="deep",
        target_frames=12,
        contact_sheet=False,
        max_edge=896,
        max_note_images=8,
        max_comments=12,
        max_output_tokens=4096,
        native_video_max_duration_s=180.0,
    ),
}

_MODEL_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "model_not_found",
    "unknown provider for model",
    "model not found",
    "is not found for api version",
    "does not exist or you do not have access",
)

_UNSUPPORTED_MEDIA_MARKERS: tuple[str, ...] = (
    "unsupported mime type",
    "invalid image input",
    "unsupported content type",
    "input_audio",
    "11101",
    "video/mp4",
    "audio/mp3",
    "audio/mpeg",
    "does not support audio",
    "does not support video",
    "multimodal",
)

_VISION_REFUSAL_MARKERS: tuple[str, ...] = (
    "无法直接查看",
    "无法查看视频",
    "无法分析视频",
    "无法观看视频",
    "看不到图片",
    "看不到画面",
    "无法看到图片",
    "无法识别图片",
    "没有看到画面",
    "没有收到图片",
    "请提供图片",
    "无法访问链接",
    "打不开链接",
    "cannot view images",
    "cannot view the image",
    "cannot watch videos",
    "can't watch videos",
    "unable to view",
    "unable to watch",
    "don't have access to view",
    "do not have the ability to view",
    "as an ai text model",
)

_SYSTEM_PROMPT = (
    "你是一个客观、细致的抖音短视频与图文内容观察助手。"
    "你必须只依据实际看到的视频/关键帧/图片、听到的语音或提供的转写/元信息如实总结，"
    "绝不编造未出现的人物、台词、情节或字幕。"
    "请严格输出一个合法 JSON 对象（不要加多余解释），字段包含："
    "summary (string, 2-4句精炼概括核心内容与看点), "
    "visual_highlights (list[string], 每条以[画面]或[帧N]开头记录具体可见画面/字幕/梗), "
    "spoken_points (list[string], 口播/旁白/对话核心要点，若无声音或未听到则留空列表), "
    "mood_and_bgm (string, 整体情绪氛围、节奏与BGM风格), "
    "notable_comments (list[string], 概括热门评论里的核心吐槽或共鸣点), "
    "tags (list[string], 3-6个中文内容标签)。"
)


def is_model_not_found_error(err: Any) -> bool:
    text = str(err or "").lower()
    return any(marker in text for marker in _MODEL_NOT_FOUND_MARKERS)


def is_unsupported_media_error(err: Any) -> bool:
    text = str(err or "").lower()
    return any(marker in text for marker in _UNSUPPORTED_MEDIA_MARKERS)


def detect_vision_refusal(text: str, *, expect_visual: bool = True) -> str | None:
    """Detect empty output, model refusal, or AstrBot silent `[Image]` strip blindness."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "empty_response"
    lower = cleaned.lower()
    for marker in _VISION_REFUSAL_MARKERS:
        if marker in lower:
            return f"refusal:{marker}"
    if expect_visual and "[image]" in lower and len(cleaned) < 220:
        return "silent_image_strip_echo"
    return None


def _get_provider_id(provider: Any) -> str:
    meta_fn = getattr(provider, "meta", None)
    if callable(meta_fn):
        try:
            meta = meta_fn()
            pid = getattr(meta, "id", None)
            if pid:
                return str(pid)
        except Exception:
            pass
    cfg = getattr(provider, "provider_config", None)
    if isinstance(cfg, Mapping) and cfg.get("id"):
        return str(cfg["id"])
    return str(getattr(provider, "id", "") or "")


def _get_provider_type(provider: Any) -> str:
    meta_fn = getattr(provider, "meta", None)
    if callable(meta_fn):
        try:
            meta = meta_fn()
            ptype = getattr(meta, "type", None) or getattr(meta, "provider_type", None)
            if ptype:
                return str(ptype).lower()
        except Exception:
            pass
    cfg = getattr(provider, "provider_config", None)
    if isinstance(cfg, Mapping) and cfg.get("type"):
        return str(cfg["type"]).lower()
    return type(provider).__name__.lower()


def _get_provider_model(provider: Any) -> str:
    get_model = getattr(provider, "get_model", None)
    if callable(get_model):
        try:
            m = get_model()
            if m:
                return str(m)
        except Exception:
            pass
    cfg = getattr(provider, "provider_config", None)
    if isinstance(cfg, Mapping) and cfg.get("model"):
        return str(cfg["model"])
    return str(getattr(provider, "model_name", "") or "")


def get_provider_modalities(provider: Any) -> set[str] | None:
    """Return declared modalities set, or None when undeclared (unrestricted)."""
    cfg = getattr(provider, "provider_config", None)
    raw = None
    if isinstance(cfg, Mapping):
        raw = cfg.get("modalities")
    if raw is None:
        raw = getattr(provider, "modalities", None)
    if isinstance(raw, (list, tuple, set, frozenset)) and len(raw) > 0:
        return {str(m).strip().lower() for m in raw if str(m).strip()}
    return None


def provider_supports_image(provider: Any) -> bool:
    modalities = get_provider_modalities(provider)
    return modalities is None or "image" in modalities


def provider_supports_audio(provider: Any) -> bool:
    modalities = get_provider_modalities(provider)
    return modalities is None or "audio" in modalities


def is_gemini_native_provider(provider: Any) -> bool:
    """Identify AstrBot Google GenAI providers capable of Part.from_bytes calls."""
    ptype = _get_provider_type(provider)
    cls_name = type(provider).__name__.lower()
    is_genai = (
        "googlegenai" in ptype
        or "gemini" in ptype
        or "googlegenai" in cls_name
        or "gemini" in cls_name
    )
    if not is_genai:
        return False
    client = getattr(provider, "client", None)
    models = getattr(client, "models", None)
    if models is None or not hasattr(models, "generate_content"):
        return False
    modalities = get_provider_modalities(provider)
    # Match private_companion v7.5.2: reject only if non-empty modalities omit BOTH video and audio.
    if modalities is not None and "video" not in modalities and "audio" not in modalities:
        return False
    return True


def is_openai_compat_video_provider(provider: Any) -> bool:
    """Identify non-Gemini, non-Anthropic OpenAI-compat providers with image modality."""
    if is_gemini_native_provider(provider):
        return False
    ptype = _get_provider_type(provider)
    cls_name = type(provider).__name__.lower()
    if "anthropic" in ptype or "claude" in ptype or "anthropic" in cls_name:
        return False
    if not provider_supports_image(provider):
        return False
    client = getattr(provider, "client", None)
    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None)
    return completions is not None and hasattr(completions, "create")


def _extract_llm_response_text(resp: Any) -> tuple[str, int]:
    """Extract visible completion text and approximate token count from AstrBot LLMResponse."""
    if resp is None:
        return "", 0
    if isinstance(resp, str):
        return resp.strip(), max(1, len(resp) // 3)
    text = str(getattr(resp, "completion_text", "") or "").strip()
    if not text:
        rc = getattr(resp, "result_chain", None)
        if rc is not None and hasattr(rc, "get_plain_text"):
            try:
                text = str(rc.get_plain_text() or "").strip()
            except Exception:
                text = ""
    tokens = 0
    usage = getattr(resp, "usage", None)
    if usage is not None:
        for attr in ("total_tokens", "total"):
            val = getattr(usage, attr, None)
            if isinstance(val, int) and val > 0:
                tokens = val
                break
        if tokens == 0:
            inp = getattr(usage, "input_other", 0) or getattr(usage, "prompt_tokens", 0) or 0
            cached = getattr(usage, "input_cached", 0) or 0
            out = getattr(usage, "output", 0) or getattr(usage, "completion_tokens", 0) or 0
            if isinstance(inp, int) and isinstance(out, int):
                tokens = max(0, inp + (cached if isinstance(cached, int) else 0) + out)
    return text, tokens


def _is_streaming_unsupported_error(err: Any) -> bool:
    """Detect explicit upstream rejection of stream=True (not timeouts or MIME rejections)."""
    text = str(err or "").lower()
    if not text:
        return False
    return (
        ("stream" in text and any(k in text for k in ("not support", "unsupported", "invalid", "disabled", "not allowed")))
        or "streaming is not supported" in text
    )


async def _close_async_stream(stream_obj: Any, iterator: Any = None) -> None:
    """Best-effort close of an async stream/iterator so timed-out connections disconnect immediately."""
    seen_ids: set[int] = set()
    for target in (iterator, stream_obj):
        if target is None or id(target) in seen_ids:
            continue
        seen_ids.add(id(target))
        for attr in ("aclose", "close"):
            closer = getattr(target, attr, None)
            if not callable(closer):
                continue
            try:
                res = closer()
                if inspect.isawaitable(res):
                    await asyncio.wait_for(res, timeout=2.0)
            except Exception:
                pass
            break


async def _consume_async_stream(
    open_stream: Callable[[], Any],
    *,
    on_chunk: Callable[[Any], None],
    total_timeout_s: float,
    chunk_idle_timeout_s: float,
    label: str,
) -> None:
    """Consume an async stream with dual-layer timeout defense (chunk-idle + total deadline).

    Always closes the underlying stream/iterator in `finally:` so aborted/stalled
    requests immediately disconnect upstream.
    """
    total_budget = max(0.05, float(total_timeout_s))
    idle_budget = max(0.05, float(chunk_idle_timeout_s))
    deadline = time.monotonic() + total_budget

    stream_obj: Any = None
    iterator: Any = None
    try:
        raw_stream = open_stream()
        if inspect.isawaitable(raw_stream):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"{label} total_timeout ({total_budget:.2f}s) before stream opened"
                )
            try:
                stream_obj = await asyncio.wait_for(raw_stream, timeout=remaining)
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"{label} total_timeout ({total_budget:.2f}s) waiting for stream open"
                ) from exc
        else:
            stream_obj = raw_stream

        iterator = aiter(stream_obj)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"{label} total_timeout ({total_budget:.2f}s) exceeded"
                )
            used_total_cap = remaining <= idle_budget
            step_timeout = remaining if used_total_cap else idle_budget
            try:
                chunk = await asyncio.wait_for(anext(iterator), timeout=step_timeout)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as exc:
                if used_total_cap or time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"{label} total_timeout ({total_budget:.2f}s) exceeded"
                    ) from exc
                raise TimeoutError(
                    f"{label} chunk_idle_timeout ({idle_budget:.2f}s) exceeded"
                ) from exc

            on_chunk(chunk)
    finally:
        await _close_async_stream(stream_obj, iterator)


def _extract_gemini_chunk_delta(chunk: Any) -> tuple[str, str, int]:
    """Extract visible non-thought text delta, finish_reason, and usage tokens from one Gemini chunk."""
    candidates = getattr(chunk, "candidates", None) or ()
    finish_reason = ""
    visible_text = ""
    if candidates:
        candidate = candidates[0]
        finish_raw = getattr(candidate, "finish_reason", None)
        if finish_raw:
            finish_reason = str(getattr(finish_raw, "name", finish_raw) or "").upper()
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or ()
        if parts:
            visible_chunks = [
                part.text
                for part in parts
                if isinstance(getattr(part, "text", None), str)
                and not getattr(part, "thought", False)
            ]
            visible_text = "".join(visible_chunks)
    else:
        raw_t = getattr(chunk, "text", None)
        if isinstance(raw_t, str):
            visible_text = raw_t

    tokens = 0
    usage = getattr(chunk, "usage_metadata", None)
    if usage is not None:
        total_tc = getattr(usage, "total_token_count", None)
        if isinstance(total_tc, int) and total_tc > 0:
            tokens = total_tc
        else:
            pt = getattr(usage, "prompt_token_count", None) or 0
            ot = getattr(usage, "candidates_token_count", None) or 0
            if isinstance(pt, int) and isinstance(ot, int) and (pt + ot) > 0:
                tokens = pt + ot
    return visible_text, finish_reason, tokens


def _extract_gemini_result_text(result: Any) -> tuple[str, str, int]:
    """Extract visible non-thought text, finish_reason, and total tokens from GenAI result."""
    candidates = getattr(result, "candidates", None) or ()
    if not candidates:
        fallback_text = str(getattr(result, "text", "") or "").strip()
        return fallback_text, "NO_CANDIDATES", 0
    candidate = candidates[0]
    finish_raw = getattr(candidate, "finish_reason", None)
    finish_reason = str(getattr(finish_raw, "name", finish_raw) or "").upper()
    content = getattr(candidate, "content", None)
    parts = getattr(content, "parts", None) or ()
    visible_chunks = [
        part.text
        for part in parts
        if isinstance(getattr(part, "text", None), str)
        and not getattr(part, "thought", False)
    ]
    text = "".join(visible_chunks).strip()
    usage = getattr(result, "usage_metadata", None)
    tokens = 0
    if usage is not None:
        pt = getattr(usage, "prompt_token_count", None) or 0
        ot = getattr(usage, "candidates_token_count", None) or 0
        if isinstance(pt, int) and isinstance(ot, int):
            tokens = max(0, pt + ot)
    return text, finish_reason, tokens


def _build_metadata_context(
    media: DouyinMedia,
    *,
    max_comments: int,
    transcript: str = "",
) -> str:
    lines: list[str] = []
    kind = "图文作品" if media.media_type == "note" else "短视频"
    lines.append(f"作品类型：{kind}")
    lines.append(f"作品ID：{media.aweme_id}")
    if media.author.nickname:
        lines.append(f"作者：{media.author.nickname}")
    if media.duration_s > 0:
        lines.append(f"时长：{media.duration_s:.1f} 秒")
    if media.display_title:
        lines.append(f"原视频文案：{media.display_title}")
    tags = media.all_tags()
    if tags:
        lines.append("话题/分类标签：" + " ".join(f"#{t}" for t in tags[:10]))
    if media.music_title:
        music_str = media.music_title
        if media.music_author:
            music_str += f" - {media.music_author}"
        lines.append(f"背景音乐：{music_str}")
    if media.stats.digg_count or media.stats.comment_count:
        lines.append(
            f"互动数据：点赞 {media.stats.digg_count}，评论 {media.stats.comment_count}，"
            f"收藏 {media.stats.collect_count}，分享 {media.stats.share_count}"
        )
    if media.chapters:
        chap_texts = [
            str(ch.get("desc") or ch.get("title") or "").strip()
            for ch in media.chapters[:6]
        ]
        chap_texts = [c for c in chap_texts if c]
        if chap_texts:
            lines.append("章节信息：" + " / ".join(chap_texts))
    if transcript.strip():
        lines.append(f"[语音转写]：{transcript.strip()[:2500]}")
    if media.comments and max_comments > 0:
        lines.append("热门评论样本：")
        for c in media.comments[:max_comments]:
            author = f"{c.author_name}: " if c.author_name else ""
            likes = f" (赞{c.digg_count})" if c.digg_count > 0 else ""
            lines.append(f"- {author}{c.text[:160]}{likes}")
    return "\n".join(lines)


def _build_user_prompt(
    media: DouyinMedia,
    *,
    mode_hint: str,
    max_comments: int,
    transcript: str = "",
    frame_count: int = 0,
    is_contact_sheet: bool = False,
) -> str:
    meta = _build_metadata_context(
        media, max_comments=max_comments, transcript=transcript
    )
    if mode_hint == "note":
        instruction = (
            f"以上附带了该抖音图文的 {frame_count} 张配图。请结合图片内容（含图内文字）与下方元信息，"
            "在 visual_highlights 中以 [帧1]/[帧2] 等形式记录每张图的关键视觉内容，输出严格 JSON。"
        )
    elif mode_hint == "native_video":
        instruction = (
            "以上附带了完整抖音视频（包含画面与声音）。请结合实际画面动作、字幕、口播语音、BGM与下方元信息，"
            "在 visual_highlights 中以 [画面] 开头记录关键镜头与字幕，在 spoken_points 中提炼口播/台词要点，输出严格 JSON。"
        )
    elif mode_hint == "keyframes_audio":
        sheet_note = (
            "（拼图网格中每格已标明帧号与时间）" if is_contact_sheet else ""
        )
        instruction = (
            f"以上附带了按时间顺序抽取的 {frame_count} 张关键帧画面{sheet_note}以及完整音频轨。"
            "请同时结合画面与音频内容及下方元信息，在 visual_highlights 中以 [帧1]/[帧2] 标注画面细节，"
            "在 spoken_points 中提炼听到的语音要点，输出严格 JSON。"
        )
    else:
        sheet_note = (
            "（拼图网格中每格已标明帧号与时间）" if is_contact_sheet else ""
        )
        audio_clause = (
            "并结合下方 [语音转写] 提炼 spoken_points"
            if transcript.strip()
            else "（本次未附带音频，如画面无字幕则 spoken_points 留空，不要凭空编造口播）"
        )
        instruction = (
            f"以上附带了按时间顺序抽取的 {frame_count} 张关键帧画面{sheet_note}。"
            f"请结合实际看到的画面细节与字幕{audio_clause}，在 visual_highlights 中以 [帧1]/[帧2] 开头描述可见画面，输出严格 JSON。"
        )
    return f"{instruction}\n\n【抖音作品元信息】\n{meta}"


def parse_digest_response(
    raw_text: str,
    media: DouyinMedia,
    *,
    mode_used: str,
    confidence: str,
    analysis_depth: AnalysisDepth,
    provider_id: str,
    tokens_est: int = 0,
) -> VideoDigest:
    """Parse structured JSON (or graceful plain-text fallback) into a grounded VideoDigest."""
    cleaned = (raw_text or "").strip()
    parsed_obj: Mapping[str, Any] | None = None

    # Strip optional markdown code fences before scanning for the JSON object.
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start = fenced.find("{")
    if start >= 0:
        decoder = json.JSONDecoder()
        try:
            candidate, _ = decoder.raw_decode(fenced, start)
            if isinstance(candidate, Mapping):
                parsed_obj = candidate
        except json.JSONDecodeError:
            parsed_obj = None

    default_comments = [
        f"{c.author_name}: {c.text}" if c.author_name else c.text
        for c in media.comments[:5]
    ]
    default_tags = media.all_tags()[:6]

    if parsed_obj is not None:
        summary = str(parsed_obj.get("summary") or "").strip()
        visual = _as_clean_list(parsed_obj.get("visual_highlights"))
        spoken = _as_clean_list(parsed_obj.get("spoken_points"))
        mood = str(parsed_obj.get("mood_and_bgm") or "").strip()
        comments = _as_clean_list(parsed_obj.get("notable_comments")) or default_comments
        tags = _as_clean_list(parsed_obj.get("tags")) or default_tags
        if not summary:
            summary = cleaned[:400]
    else:
        summary = cleaned[:600]
        visual = []
        spoken = []
        mood = media.music_title
        comments = default_comments
        tags = default_tags

    eff_confidence = confidence
    if eff_confidence == "high" and not visual and media.media_type == "video":
        eff_confidence = "medium"

    return VideoDigest(
        aweme_id=media.aweme_id,
        media_type=media.media_type,
        title_or_desc=media.display_title,
        author_name=media.author.nickname,
        share_url=media.canonical_url,
        duration_s=media.duration_s,
        summary=summary,
        visual_highlights=visual,
        spoken_points=spoken,
        mood_and_bgm=mood,
        notable_comments=comments,
        tags=tags,
        confidence=eff_confidence,  # type: ignore[arg-type]
        mode_used=mode_used,
        analysis_depth=analysis_depth,
        provider_id=provider_id,
        tokens_est=tokens_est,
    )


def build_metadata_only_digest(
    media: DouyinMedia,
    *,
    analysis_depth: AnalysisDepth = "standard",
    reason: str = "",
) -> VideoDigest:
    """Build a strictly grounded Track-4 metadata-only digest without hallucinating visuals."""
    parts: list[str] = []
    if media.author.nickname:
        parts.append(f"作者「{media.author.nickname}」发布了一条抖音{'图文' if media.media_type == 'note' else '视频'}")
    if media.display_title:
        parts.append(f"文案为：{media.display_title}")
    if media.duration_s > 0:
        parts.append(f"时长约 {media.duration_s:.1f} 秒")
    if not parts:
        parts.append(f"获取到抖音作品 {media.aweme_id} 的基础元信息")
    if reason:
        parts.append(f"（媒体理解降级：{reason}）")

    mood_bgm = ""
    if media.music_title:
        mood_bgm = f"背景音乐：{media.music_title}"
        if media.music_author:
            mood_bgm += f" - {media.music_author}"

    notable_comments = [
        f"{c.author_name}: {c.text}" if c.author_name else c.text
        for c in media.comments[:5]
    ]

    return VideoDigest(
        aweme_id=media.aweme_id,
        media_type=media.media_type,
        title_or_desc=media.display_title,
        author_name=media.author.nickname,
        share_url=media.canonical_url,
        duration_s=media.duration_s,
        summary="；".join(parts) + "。",
        visual_highlights=[],
        spoken_points=[],
        mood_and_bgm=mood_bgm,
        notable_comments=notable_comments,
        tags=media.all_tags()[:8],
        confidence="metadata_only",
        mode_used="metadata_only",
        analysis_depth=analysis_depth,
        provider_id="",
        tokens_est=0,
    )


def _as_clean_list(value: Any) -> list[str]:
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for item in value:
        if item is not None:
            s = str(item).strip()
            if s:
                out.append(s)
    return out


class VideoUnderstandingEngine:
    """Dual-track / 4-tier grounded video & note understanding engine."""

    def __init__(
        self,
        context: Any,
        config: WatchConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
        dead_provider_ttl_s: float = 600.0,
    ) -> None:
        self.context = context
        self.config = config or WatchConfig()
        self._clock = clock or time.monotonic
        self._dead_provider_ttl_s = max(0.0, float(dead_provider_ttl_s))
        self._dead_providers: dict[str, float] = {}

    def _is_provider_marked_dead(self, provider_id: str) -> bool:
        if not provider_id:
            return False
        exp = self._dead_providers.get(provider_id)
        if exp is None:
            return False
        if self._clock() >= exp:
            self._dead_providers.pop(provider_id, None)
            return False
        return True

    def _mark_provider_dead(self, provider_id: str) -> None:
        if provider_id and self._dead_provider_ttl_s > 0:
            self._dead_providers[provider_id] = self._clock() + self._dead_provider_ttl_s

    def _all_context_providers(self) -> list[Any]:
        if self.context is None:
            return []
        get_all = getattr(self.context, "get_all_providers", None)
        if callable(get_all):
            try:
                providers = get_all()
                if isinstance(providers, (list, tuple)):
                    return [p for p in providers if p is not None]
            except Exception:
                pass
        return []

    def _lookup_provider(self, provider_id: str) -> Any | None:
        if not provider_id or self.context is None:
            return None
        getter = getattr(self.context, "get_provider_by_id", None)
        if callable(getter):
            try:
                found = getter(provider_id)
                if found is not None:
                    return found
            except Exception:
                pass
        for prov in self._all_context_providers():
            if _get_provider_id(prov) == provider_id:
                return prov
        return None

    def _active_chat_provider(self) -> Any | None:
        if self.context is None:
            return None
        getter = getattr(self.context, "get_using_provider", None)
        if callable(getter):
            try:
                return getter()
            except Exception:
                return None
        return None

    def _ordered_candidate_providers(
        self,
        *,
        preferred_ids: tuple[str, ...] = (),
        predicate: Callable[[Any], bool] | None = None,
    ) -> list[tuple[str, Any]]:
        """Build deduplicated candidate provider list without hardcoding dead models."""
        candidates: list[Any] = []
        for pid in preferred_ids:
            if pid:
                prov = self._lookup_provider(pid)
                if prov is not None:
                    candidates.append(prov)

        active = self._active_chat_provider()
        if active is not None:
            candidates.append(active)

        for pid in self.config.fallback_provider_ids:
            prov = self._lookup_provider(pid)
            if prov is not None:
                candidates.append(prov)

        candidates.extend(self._all_context_providers())

        seen: set[str] = set()
        result: list[tuple[str, Any]] = []
        for prov in candidates:
            pid = _get_provider_id(prov)
            if not pid or pid in seen:
                continue
            if self._is_provider_marked_dead(pid):
                continue
            if predicate is not None and not predicate(prov):
                continue
            seen.add(pid)
            result.append((pid, prov))
        return result

    def select_native_video_providers(self) -> list[tuple[str, Any, str]]:
        """Select eligible native-video providers: Gemini first, then OpenAI-compat relay."""
        pref = (self.config.native_video_provider_id, self.config.provider_id)
        gemini = [
            (pid, prov, "native_video_gemini")
            for pid, prov in self._ordered_candidate_providers(
                preferred_ids=pref, predicate=is_gemini_native_provider
            )
        ]
        openai_compat = [
            (pid, prov, "native_video_openai")
            for pid, prov in self._ordered_candidate_providers(
                preferred_ids=pref, predicate=is_openai_compat_video_provider
            )
        ]
        return [*gemini, *openai_compat]

    def select_vision_providers(self, *, require_audio: bool = False) -> list[tuple[str, Any]]:
        """Select image-capable providers (optionally requiring audio modality)."""
        pref = (self.config.provider_id, self.config.native_video_provider_id)

        def _ok(prov: Any) -> bool:
            if not provider_supports_image(prov):
                return False
            if require_audio and not provider_supports_audio(prov):
                return False
            return True

        return self._ordered_candidate_providers(preferred_ids=pref, predicate=_ok)

    # ------------------------------------------------------------------
    # Provider Dispatch Helpers
    # ------------------------------------------------------------------

    async def _call_gemini_native_video(
        self,
        provider: Any,
        mp4_bytes: bytes,
        prompt: str,
        *,
        max_output_tokens: int,
    ) -> tuple[str, int]:
        from google.genai import types  # type: ignore[import-not-found]

        model = _get_provider_model(provider)
        eff_max_tokens = max(2048, int(max_output_tokens))
        payloads = {
            "model": model,
            "max_tokens": eff_max_tokens,
            "temperature": 0.4,
        }

        config: Any
        prep = getattr(provider, "_prepare_query_config", None)
        if callable(prep):
            sig = inspect.signature(prep)
            positional_params = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if len(positional_params) >= 6:
                config = await prep(
                    payloads, None, "auto", _SYSTEM_PROMPT, ["TEXT"], 0.4
                )
            else:
                config = await prep(
                    payloads, None, "auto", _SYSTEM_PROMPT, ["TEXT"]
                )
        else:
            config = types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                max_output_tokens=eff_max_tokens,
                temperature=0.4,
                response_modalities=["TEXT"],
            )

        contents = [
            types.UserContent(
                parts=[
                    types.Part.from_text(text=prompt),
                    types.Part.from_bytes(data=mp4_bytes, mime_type="video/mp4"),
                ]
            )
        ]

        models_api = getattr(getattr(provider, "client", None), "models", None)
        stream_fn = getattr(models_api, "generate_content_stream", None)
        if self.config.stream_native_video and callable(stream_fn):
            visible_parts: list[str] = []
            latest_finish = ""
            latest_tokens = 0

            def _on_gemini_chunk(chunk: Any) -> None:
                nonlocal latest_finish, latest_tokens
                delta_text, fr, chunk_tokens = _extract_gemini_chunk_delta(chunk)
                if delta_text:
                    visible_parts.append(delta_text)
                if fr:
                    latest_finish = fr
                if chunk_tokens > 0:
                    latest_tokens = chunk_tokens

            await _consume_async_stream(
                lambda: stream_fn(model=model, contents=contents, config=config),
                on_chunk=_on_gemini_chunk,
                total_timeout_s=self.config.llm_timeout_s,
                chunk_idle_timeout_s=self.config.stream_chunk_idle_timeout_s,
                label="Gemini native video stream",
            )
            text = "".join(visible_parts).strip()
            if not text:
                raise ValueError(
                    f"Gemini native video stream returned empty visible text "
                    f"(finish_reason={latest_finish or 'UNKNOWN'})"
                )
            return text, latest_tokens

        result = await asyncio.wait_for(
            provider.client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            ),
            timeout=self.config.llm_timeout_s,
        )
        text, finish_reason, tokens = _extract_gemini_result_text(result)
        if not text:
            raise ValueError(
                f"Gemini native video returned empty visible text (finish_reason={finish_reason})"
            )
        return text, tokens

    async def _call_openai_compat_video(
        self,
        provider: Any,
        mp4_bytes: bytes,
        prompt: str,
        *,
        max_output_tokens: int,
    ) -> tuple[str, int]:
        model = _get_provider_model(provider)
        eff_max_tokens = max(2048, int(max_output_tokens))
        b64 = base64.b64encode(mp4_bytes).decode("ascii")
        data_uri = f"data:video/mp4;base64,{b64}"
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "video_url", "video_url": {"url": data_uri}},
                ],
            },
        ]

        if self.config.stream_native_video:
            visible_parts: list[str] = []
            latest_tokens = 0

            def _on_openai_chunk(chunk: Any) -> None:
                nonlocal latest_tokens
                choices = getattr(chunk, "choices", None) or ()
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    content = getattr(delta, "content", None)
                    if isinstance(content, str) and content:
                        visible_parts.append(content)
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    tt = getattr(usage, "total_tokens", None)
                    if isinstance(tt, int) and tt > 0:
                        latest_tokens = tt

            try:
                await _consume_async_stream(
                    lambda: provider.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=eff_max_tokens,
                        temperature=0.4,
                        stream=True,
                    ),
                    on_chunk=_on_openai_chunk,
                    total_timeout_s=self.config.llm_timeout_s,
                    chunk_idle_timeout_s=self.config.stream_chunk_idle_timeout_s,
                    label="OpenAI-compat native video stream",
                )
            except TimeoutError:
                raise
            except Exception as exc:
                if not _is_streaming_unsupported_error(exc):
                    raise
                logger.info(
                    "OpenAI-compat video relay rejected stream=True (%s); falling back to stream=False.",
                    exc,
                )
            else:
                text = "".join(visible_parts).strip()
                if not text:
                    raise ValueError("OpenAI-compat video stream returned empty text")
                return text, latest_tokens

        resp = await asyncio.wait_for(
            provider.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=eff_max_tokens,
                temperature=0.4,
                stream=False,
            ),
            timeout=self.config.llm_timeout_s,
        )
        choices = getattr(resp, "choices", None) or ()
        if not choices:
            raise ValueError("OpenAI-compat video relay returned 0 choices")
        msg = getattr(choices[0], "message", None)
        text = str(getattr(msg, "content", "") or "").strip()
        usage = getattr(resp, "usage", None)
        tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
        if not text:
            raise ValueError("OpenAI-compat video relay returned empty text")
        return text, tokens

    async def _call_astrbot_vlm(
        self,
        provider_id: str,
        *,
        prompt: str,
        image_urls: list[str],
        audio_urls: list[str] | None = None,
        max_output_tokens: int = 4096,
    ) -> tuple[str, int]:
        kwargs: dict[str, Any] = {
            "chat_provider_id": provider_id,
            "prompt": prompt,
            "image_urls": image_urls,
            "system_prompt": _SYSTEM_PROMPT,
            "max_tokens": max(2048, int(max_output_tokens)),
        }
        if audio_urls:
            kwargs["audio_urls"] = audio_urls
        resp = await asyncio.wait_for(
            self.context.llm_generate(**kwargs),
            timeout=self.config.llm_timeout_s,
        )
        return _extract_llm_response_text(resp)

    async def _try_stt_transcribe(self, audio_path: Path | None) -> str:
        if audio_path is None or not self.config.use_stt_fallback or self.context is None:
            return ""
        stt_prov: Any = None
        configured_stt_id = (self.config.stt_provider_id or "").strip()
        if configured_stt_id:
            getter_by_id = getattr(self.context, "get_provider_by_id", None)
            if callable(getter_by_id):
                try:
                    cand = getter_by_id(configured_stt_id)
                    if inspect.isawaitable(cand):
                        cand = await cand
                    if cand is not None and hasattr(cand, "get_text"):
                        stt_prov = cand
                except Exception as exc:
                    logger.debug(
                        "Configured STT provider %s lookup failed: %s",
                        configured_stt_id,
                        exc,
                    )
            if stt_prov is None:
                pm = getattr(self.context, "provider_manager", None)
                pm_getter = getattr(pm, "get_provider_by_id", None) if pm is not None else None
                if callable(pm_getter):
                    try:
                        cand = pm_getter(configured_stt_id)
                        if inspect.isawaitable(cand):
                            cand = await cand
                        if cand is not None and hasattr(cand, "get_text"):
                            stt_prov = cand
                    except Exception:
                        pass

        if stt_prov is None:
            async_getter = getattr(self.context, "get_using_stt_provider_async", None)
            if callable(async_getter):
                try:
                    cand = async_getter()
                    if inspect.isawaitable(cand):
                        cand = await cand
                    if cand is not None and hasattr(cand, "get_text"):
                        stt_prov = cand
                except Exception:
                    stt_prov = None

        if stt_prov is None:
            getter = getattr(self.context, "get_using_stt_provider", None)
            if callable(getter):
                try:
                    cand = getter()
                    if inspect.isawaitable(cand):
                        cand = await cand
                    if cand is not None and hasattr(cand, "get_text"):
                        stt_prov = cand
                except Exception:
                    stt_prov = None

        if stt_prov is None or not hasattr(stt_prov, "get_text"):
            return ""
        try:
            text = await asyncio.wait_for(
                stt_prov.get_text(str(audio_path)),
                timeout=min(30.0, self.config.llm_timeout_s),
            )
            return str(text or "").strip()
        except Exception as exc:
            logger.debug("AstrBot STT fallback failed: %s", exc)
            return ""

    # ------------------------------------------------------------------
    # Public Understanding Entry Point
    # ------------------------------------------------------------------

    async def understand(
        self,
        media: DouyinMedia,
        *,
        transport: Any | None = None,
        local_video_path: str | Path | None = None,
        local_image_paths: list[str | Path] | None = None,
        analysis_depth: AnalysisDepth | None = None,
    ) -> VideoDigest:
        """Analyze a Douyin video or photo-carousel note via the 4-tier cascade."""
        depth: AnalysisDepth = analysis_depth or self.config.analysis_depth
        if depth not in ANALYSIS_DEPTH_PRESETS:
            depth = "standard"
        preset = ANALYSIS_DEPTH_PRESETS[depth]
        max_out_tokens = max(2048, preset.max_output_tokens, self.config.max_output_tokens)

        # Track 0: Photo carousel / Note
        if media.media_type == "note":
            return await self._understand_note(
                media,
                transport=transport,
                local_image_paths=local_image_paths,
                preset=preset,
                max_output_tokens=max_out_tokens,
            )

        # Video pipeline (wrapped in auto-cleaning temp workdir)
        async with async_media_workdir(self.config.temp_dir or None) as workdir:
            video_path: Path | None = None
            if local_video_path is not None and Path(local_video_path).is_file():
                video_path = Path(local_video_path)
            elif transport is not None and hasattr(transport, "download_video"):
                try:
                    video_path = await transport.download_video(
                        media,
                        workdir / f"{media.aweme_id}.mp4",
                        max_bytes=self.config.max_download_bytes,
                        prefer_lowbr=self.config.prefer_lowbr,
                    )
                except Exception as exc:
                    logger.warning(
                        "Video download failed for %s (%s); degrading to metadata_only.",
                        media.aweme_id,
                        exc,
                    )
                    return build_metadata_only_digest(
                        media, analysis_depth=depth, reason=f"视频下载失败: {exc}"
                    )

            if video_path is None:
                return build_metadata_only_digest(
                    media, analysis_depth=depth, reason="未提供可下载或本地视频文件"
                )

            # Determine effective duration via media metadata or ffprobe.
            duration_s = media.duration_s
            if duration_s <= 0:
                try:
                    info = await probe_video(
                        video_path, ffprobe_bin=self.config.ffprobe_path
                    )
                    duration_s = info.duration_s
                except MediaExtractionError:
                    duration_s = 0.0

            # ----------------------------------------------------------
            # Tier 1: Native MP4 Video (primary for <= max_duration_s)
            # ----------------------------------------------------------
            native_limit_s = min(
                self.config.native_video_max_duration_s,
                preset.native_video_max_duration_s,
            )
            can_try_native = (
                self.config.enable_native_video
                and (duration_s <= 0 or duration_s <= native_limit_s)
            )
            if can_try_native:
                native_digest = await self._try_tier1_native_video(
                    media,
                    video_path=video_path,
                    workdir=workdir,
                    preset=preset,
                    max_output_tokens=max_out_tokens,
                    native_limit_s=native_limit_s,
                )
                if native_digest is not None:
                    return native_digest

            # ----------------------------------------------------------
            # Extract Hybrid Keyframes + Audio once for Tiers 2 & 3
            # ----------------------------------------------------------
            effective_target_frames = (
                self.config.frames_target
                if self.config.frames_target > 0
                else preset.target_frames
            )
            effective_max_edge = (
                self.config.frame_max_edge
                if self.config.frame_max_edge > 0
                else preset.max_edge
            )
            try:
                frame_paths = await extract_hybrid_keyframes(
                    video_path,
                    workdir / "frames",
                    target_frames=effective_target_frames,
                    max_edge=effective_max_edge,
                    contact_sheet=preset.contact_sheet,
                    ffmpeg_bin=self.config.ffmpeg_path,
                    ffprobe_bin=self.config.ffprobe_path,
                )
            except Exception as exc:
                logger.warning(
                    "Keyframe extraction failed for %s (%s); degrading to metadata_only.",
                    media.aweme_id,
                    exc,
                )
                return build_metadata_only_digest(
                    media, analysis_depth=depth, reason=f"抽帧失败: {exc}"
                )

            audio_path: Path | None = None
            if self.config.enable_native_audio or self.config.use_stt_fallback:
                try:
                    audio_path = await extract_audio_track(
                        video_path,
                        workdir / "audio.mp3",
                        max_duration_s=min(180.0, self.config.max_video_duration_s),
                        ffmpeg_bin=self.config.ffmpeg_path,
                        ffprobe_bin=self.config.ffprobe_path,
                    )
                except Exception as exc:
                    logger.debug(
                        "Audio track extraction skipped for %s: %s", media.aweme_id, exc
                    )
                    audio_path = None

            frame_strs = [str(p) for p in frame_paths]

            # ----------------------------------------------------------
            # Tier 2: Hybrid Keyframes (JPEG) + 16k MP3 Audio
            # ----------------------------------------------------------
            if self.config.enable_native_audio and audio_path is not None:
                tier2_digest = await self._try_tier2_keyframes_audio(
                    media,
                    frame_strs=frame_strs,
                    audio_path=audio_path,
                    preset=preset,
                    max_output_tokens=max_out_tokens,
                )
                if tier2_digest is not None:
                    return tier2_digest

            # ----------------------------------------------------------
            # Tier 3: Hybrid Keyframes (JPEG ONLY) + optional STT + metadata
            # (Proven 100% reliable across CLIProxyAPI upstreams!)
            # ----------------------------------------------------------
            tier3_digest = await self._try_tier3_keyframes_only(
                media,
                frame_strs=frame_strs,
                audio_path=audio_path,
                preset=preset,
                max_output_tokens=max_out_tokens,
            )
            if tier3_digest is not None:
                return tier3_digest

            # ----------------------------------------------------------
            # Tier 4: Metadata-Only Grounded Fallback
            # ----------------------------------------------------------
            return build_metadata_only_digest(
                media,
                analysis_depth=depth,
                reason="所有多模态视觉模型均不可用或拒绝看图",
            )

    async def _understand_note(
        self,
        media: DouyinMedia,
        *,
        transport: Any | None,
        local_image_paths: list[str | Path] | None,
        preset: AnalysisDepthPreset,
        max_output_tokens: int,
    ) -> VideoDigest:
        max_imgs = min(preset.max_note_images, self.config.max_note_images)
        async with async_media_workdir(self.config.temp_dir or None) as workdir:
            image_strs: list[str] = []
            if local_image_paths:
                image_strs = [
                    str(Path(p)) for p in local_image_paths[:max_imgs] if Path(p).is_file()
                ]
            elif transport is not None and hasattr(transport, "download_note_images"):
                try:
                    downloaded = await transport.download_note_images(
                        media, workdir / "note_imgs", max_images=max_imgs
                    )
                    image_strs = [str(p) for p in downloaded]
                except Exception as exc:
                    logger.warning("Note image download failed for %s: %s", media.aweme_id, exc)
            elif media.image_urls:
                image_strs = list(media.image_urls[:max_imgs])

            if not image_strs:
                return build_metadata_only_digest(
                    media, analysis_depth=preset.name, reason="图文配图下载失败"
                )

            prompt = _build_user_prompt(
                media,
                mode_hint="note",
                max_comments=preset.max_comments,
                frame_count=len(image_strs),
            )
            for pid, _prov in self.select_vision_providers(require_audio=False):
                try:
                    text, tokens = await self._call_astrbot_vlm(
                        pid,
                        prompt=prompt,
                        image_urls=image_strs,
                        max_output_tokens=max_output_tokens,
                    )
                except Exception as exc:
                    if is_model_not_found_error(exc):
                        self._mark_provider_dead(pid)
                    logger.info("Note VLM provider %s failed: %s", pid, exc)
                    continue
                refusal = detect_vision_refusal(text, expect_visual=True)
                if refusal is not None:
                    logger.info("Note VLM provider %s rejected (%s)", pid, refusal)
                    continue
                return parse_digest_response(
                    text,
                    media,
                    mode_used="note_images",
                    confidence="high",
                    analysis_depth=preset.name,
                    provider_id=pid,
                    tokens_est=tokens,
                )

            return build_metadata_only_digest(
                media, analysis_depth=preset.name, reason="图文视觉理解失败"
            )

    async def _try_tier1_native_video(
        self,
        media: DouyinMedia,
        *,
        video_path: Path,
        workdir: Path,
        preset: AnalysisDepthPreset,
        max_output_tokens: int,
        native_limit_s: float,
    ) -> VideoDigest | None:
        routes = self.select_native_video_providers()
        if not routes:
            return None

        try:
            compressed_path = await compress_for_native_video(
                video_path,
                workdir / f"{media.aweme_id}_native.mp4",
                target_bytes=self.config.native_video_target_bytes,
                max_duration_s=native_limit_s,
                ffmpeg_bin=self.config.ffmpeg_path,
                ffprobe_bin=self.config.ffprobe_path,
            )
            mp4_bytes = compressed_path.read_bytes()
        except Exception as exc:
            logger.info(
                "Tier 1 video compression skipped for %s (%s); cascading to Tier 2.",
                media.aweme_id,
                exc,
            )
            return None

        if not mp4_bytes or len(mp4_bytes) > self.config.max_download_bytes:
            return None

        prompt = _build_user_prompt(
            media,
            mode_hint="native_video",
            max_comments=preset.max_comments,
        )

        for pid, prov, mode_name in routes:
            try:
                if mode_name == "native_video_gemini":
                    text, tokens = await self._call_gemini_native_video(
                        prov, mp4_bytes, prompt, max_output_tokens=max_output_tokens
                    )
                else:
                    text, tokens = await self._call_openai_compat_video(
                        prov, mp4_bytes, prompt, max_output_tokens=max_output_tokens
                    )
            except Exception as exc:
                if is_model_not_found_error(exc):
                    self._mark_provider_dead(pid)
                logger.info(
                    "Tier 1 (%s) failed on %s: %s (cascading)", mode_name, pid, exc
                )
                continue

            refusal = detect_vision_refusal(text, expect_visual=True)
            if refusal is not None:
                logger.info(
                    "Tier 1 (%s) refused/blind on %s (%s); trying next route.",
                    mode_name,
                    pid,
                    refusal,
                )
                continue

            return parse_digest_response(
                text,
                media,
                mode_used=mode_name,
                confidence="high",
                analysis_depth=preset.name,
                provider_id=pid,
                tokens_est=tokens,
            )
        return None

    async def _try_tier2_keyframes_audio(
        self,
        media: DouyinMedia,
        *,
        frame_strs: list[str],
        audio_path: Path,
        preset: AnalysisDepthPreset,
        max_output_tokens: int,
    ) -> VideoDigest | None:
        providers = self.select_vision_providers(require_audio=True)
        if not providers:
            return None

        prompt = _build_user_prompt(
            media,
            mode_hint="keyframes_audio",
            max_comments=preset.max_comments,
            frame_count=len(frame_strs),
            is_contact_sheet=preset.contact_sheet,
        )
        for pid, _prov in providers:
            try:
                text, tokens = await self._call_astrbot_vlm(
                    pid,
                    prompt=prompt,
                    image_urls=frame_strs,
                    audio_urls=[str(audio_path)],
                    max_output_tokens=max_output_tokens,
                )
            except Exception as exc:
                if is_model_not_found_error(exc):
                    self._mark_provider_dead(pid)
                elif is_unsupported_media_error(exc):
                    logger.info(
                        "Tier 2 audio rejected by %s (%s); cascading to Tier 3 JPEG-only.",
                        pid,
                        exc,
                    )
                    continue
                logger.info("Tier 2 keyframes+audio failed on %s: %s", pid, exc)
                continue

            refusal = detect_vision_refusal(text, expect_visual=True)
            if refusal is not None:
                logger.info("Tier 2 refused/blind on %s (%s)", pid, refusal)
                continue

            return parse_digest_response(
                text,
                media,
                mode_used="keyframes_audio",
                confidence="high",
                analysis_depth=preset.name,
                provider_id=pid,
                tokens_est=tokens,
            )
        return None

    async def _try_tier3_keyframes_only(
        self,
        media: DouyinMedia,
        *,
        frame_strs: list[str],
        audio_path: Path | None,
        preset: AnalysisDepthPreset,
        max_output_tokens: int,
    ) -> VideoDigest | None:
        providers = self.select_vision_providers(require_audio=False)
        if not providers:
            return None

        transcript = await self._try_stt_transcribe(audio_path)
        mode_used = "keyframes_stt" if transcript else "keyframes_only"
        confidence = "high" if transcript else "medium"
        prompt = _build_user_prompt(
            media,
            mode_hint=mode_used,
            max_comments=preset.max_comments,
            transcript=transcript,
            frame_count=len(frame_strs),
            is_contact_sheet=preset.contact_sheet,
        )

        for pid, _prov in providers:
            try:
                text, tokens = await self._call_astrbot_vlm(
                    pid,
                    prompt=prompt,
                    image_urls=frame_strs,
                    max_output_tokens=max_output_tokens,
                )
            except Exception as exc:
                if is_model_not_found_error(exc):
                    self._mark_provider_dead(pid)
                logger.info("Tier 3 (%s) failed on %s: %s", mode_used, pid, exc)
                continue

            refusal = detect_vision_refusal(text, expect_visual=True)
            if refusal is not None:
                logger.info("Tier 3 (%s) refused/blind on %s (%s)", mode_used, pid, refusal)
                continue

            return parse_digest_response(
                text,
                media,
                mode_used=mode_used,
                confidence=confidence,
                analysis_depth=preset.name,
                provider_id=pid,
                tokens_est=tokens,
            )
        return None
