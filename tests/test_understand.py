"""Unit tests for douyin_watch.media.understand (4-tier cascade & CLIProxyAPI guards)."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import types as pytypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from douyin_watch.media.understand import (
    VideoUnderstandingEngine,
    detect_vision_refusal,
    is_model_not_found_error,
    is_unsupported_media_error,
    parse_digest_response,
)
from douyin_watch.models import (
    DouyinAuthor,
    DouyinComment,
    DouyinMedia,
    WatchConfig,
)


@dataclass
class _FakeMeta:
    id: str
    type: str


@dataclass
class _FakeUsage:
    total_tokens: int = 1200


@dataclass
class _FakeLLMResp:
    completion_text: str
    usage: _FakeUsage | None = None


class _FakeGeminiProvider:
    def __init__(
        self,
        pid: str,
        model: str,
        *,
        modalities: list[str] | None = None,
        generate_fn: Any = None,
        five_arg_config: bool = True,
    ) -> None:
        self._pid = pid
        self._model = model
        self.provider_config = {
            "id": pid,
            "type": "googlegenai_chat_completion",
            "model": model,
            "modalities": modalities if modalities is not None else ["text", "image", "audio"],
        }
        self._five_arg_config = five_arg_config
        self.last_config_payloads: dict[str, Any] = {}

        class _Models:
            async def generate_content(inner_self, **kwargs: Any) -> Any:
                return await generate_fn(**kwargs)

        class _Client:
            models = _Models()

        self.client = _Client()
        if five_arg_config:
            self._prepare_query_config = self._prep5  # type: ignore[assignment]
        else:
            self._prepare_query_config = self._prep6  # type: ignore[assignment]

    def meta(self) -> _FakeMeta:
        return _FakeMeta(id=self._pid, type="googlegenai_chat_completion")

    def get_model(self) -> str:
        return self._model

    async def _prep5(
        self, payloads: dict, tools=None, tool_choice="auto", system_instruction=None, modalities=None
    ) -> dict[str, Any]:
        self.last_config_payloads = dict(payloads)
        return {"payloads": payloads, "system": system_instruction}

    async def _prep6(
        self,
        payloads: dict,
        tools=None,
        tool_choice="auto",
        system_instruction=None,
        modalities=None,
        temperature=0.7,
    ) -> dict[str, Any]:
        self.last_config_payloads = dict(payloads)
        return {"payloads": payloads, "temperature": temperature}


class _FakeTextOnlyProvider:
    def __init__(self, pid: str) -> None:
        self._pid = pid
        self.provider_config = {
            "id": pid,
            "type": "openai_chat_completion",
            "model": "text-only",
            "modalities": ["text"],
        }

    def meta(self) -> _FakeMeta:
        return _FakeMeta(id=self._pid, type="openai_chat_completion")

    def get_model(self) -> str:
        return "text-only"


class _FakeSTT:
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript

    async def get_text(self, audio_url: str) -> str:
        return self.transcript


class _FakeContext:
    def __init__(
        self,
        providers: list[Any],
        *,
        active: Any = None,
        llm_generate_fn: Any = None,
        stt: Any = None,
    ) -> None:
        self._providers = providers
        self._active = active or (providers[0] if providers else None)
        self._llm_generate_fn = llm_generate_fn
        self._stt = stt
        self.calls: list[dict[str, Any]] = []

    def get_all_providers(self) -> list[Any]:
        return list(self._providers)

    def get_provider_by_id(self, pid: str) -> Any | None:
        for p in self._providers:
            if p.meta().id == pid:
                return p
        return None

    def get_using_provider(self) -> Any | None:
        return self._active

    def get_using_stt_provider(self) -> Any | None:
        return self._stt

    async def llm_generate(self, **kwargs: Any) -> _FakeLLMResp:
        self.calls.append(kwargs)
        return await self._llm_generate_fn(**kwargs)


def _install_fake_google_genai(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide a lightweight google.genai.types shim when google-genai is not installed."""
    if "google.genai" in sys.modules:
        return
    google_mod = pytypes.ModuleType("google")
    genai_mod = pytypes.ModuleType("google.genai")
    types_mod = pytypes.ModuleType("google.genai.types")

    class _Part:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

        @classmethod
        def from_text(cls, *, text: str) -> _Part:
            return cls(text=text)

        @classmethod
        def from_bytes(cls, *, data: bytes, mime_type: str) -> _Part:
            return cls(data=data, mime_type=mime_type)

    class _UserContent:
        def __init__(self, *, parts: list[Any]) -> None:
            self.parts = parts

    class _GenerateContentConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    types_mod.Part = _Part  # type: ignore[attr-defined]
    types_mod.UserContent = _UserContent  # type: ignore[attr-defined]
    types_mod.GenerateContentConfig = _GenerateContentConfig  # type: ignore[attr-defined]
    genai_mod.types = types_mod  # type: ignore[attr-defined]
    google_mod.genai = genai_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)


def _sample_video_media() -> DouyinMedia:
    return DouyinMedia(
        aweme_id="6914948781100338440",
        media_type="video",
        desc="粉发女生在暖橙色光影里微笑 #氛围感",
        duration_ms=7530,
        author=DouyinAuthor(nickname="摄影小馆"),
        music_title="暖光轻音乐",
        tags=["氛围感"],
        comments=[DouyinComment(cid="1", text="色调太治愈了", author_name="小雨", digg_count=20)],
    )


def _sample_note_media() -> DouyinMedia:
    return DouyinMedia(
        aweme_id="7312345678901234567",
        media_type="note",
        desc="三张胶片街拍分享 #胶片",
        author=DouyinAuthor(nickname="胶片日记"),
        image_urls=["https://cdn.example.com/1.jpg", "https://cdn.example.com/2.jpg"],
    )


def _good_json_payload(label: str) -> str:
    return json.dumps(
        {
            "summary": f"{label}：画面温暖柔和，粉色头发女生穿着白色毛衣微笑。",
            "visual_highlights": ["[画面] 粉发女生穿白色毛衣站在暖橙光影下"],
            "spoken_points": ["今天阳光很好"],
            "mood_and_bgm": "温暖治愈，轻柔纯音乐",
            "notable_comments": ["网友夸赞色调治愈"],
            "tags": ["氛围感", "人像"],
        },
        ensure_ascii=False,
    )


def test_error_and_refusal_classifiers() -> None:
    assert is_model_not_found_error("400 model_not_found: unknown provider for model gemini-3.8-flash")
    assert is_unsupported_media_error("400 Invalid image input: Unsupported MIME type: video/mp4")
    assert is_unsupported_media_error("400 upstream code 11101: unsupported content type: input_audio")
    assert detect_vision_refusal("抱歉，我目前无法直接查看或分析视频内容") is not None
    assert detect_vision_refusal("我看到了 [Image] 但看不清") == "silent_image_strip_echo"
    assert detect_vision_refusal("") == "empty_response"
    assert detect_vision_refusal(_good_json_payload("正常")) is None


@pytest.mark.asyncio
async def test_tier1_native_gemini_video_enforces_4096_tokens_and_part_from_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "clip.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"M" * 2048)

    async def fake_compress(src: Path, dst: Path, **kwargs: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr("douyin_watch.media.understand.compress_for_native_video", fake_compress)

    captured_calls: list[dict[str, Any]] = []

    async def fake_generate(**kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        thought_part = pytypes.SimpleNamespace(text="internal reasoning", thought=True)
        visible_part = pytypes.SimpleNamespace(text=_good_json_payload("原生视频"), thought=False)
        cand = pytypes.SimpleNamespace(
            finish_reason="STOP",
            content=pytypes.SimpleNamespace(parts=[thought_part, visible_part]),
        )
        return pytypes.SimpleNamespace(
            candidates=[cand],
            usage_metadata=pytypes.SimpleNamespace(prompt_token_count=900, candidates_token_count=200),
        )

    prov = _FakeGeminiProvider("gemini/gemini-4-hydrogen", "gemini-4-hydrogen", generate_fn=fake_generate)
    ctx = _FakeContext([prov], active=prov)
    engine = VideoUnderstandingEngine(ctx, WatchConfig(enable_native_video=True))

    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)
    assert digest.mode_used == "native_video_gemini"
    assert digest.confidence == "high"
    assert digest.provider_id == "gemini/gemini-4-hydrogen"
    assert digest.tokens_est == 1100
    assert prov.last_config_payloads["max_tokens"] >= 4096
    assert len(captured_calls) == 1
    parts = captured_calls[0]["contents"][0].parts
    part_mime = getattr(parts[1], "mime_type", None) or getattr(
        getattr(parts[1], "inline_data", None), "mime_type", None
    )
    assert part_mime == "video/mp4"


@pytest.mark.asyncio
async def test_cliproxyapi_4tier_cascade_skips_dead_model_and_degrades_to_jpeg_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproduce live CLIProxyAPI relay behavior from #15 end-to-end."""
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "clip.mp4"
    fake_mp4.write_bytes(b"MP4DATA" * 300)

    async def fake_compress(src: Path, dst: Path, **kwargs: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    async def fake_keyframes(video_path: Path, out_dir: Path, **kwargs: Any) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        f1 = out_dir / "frame_01.jpg"
        f2 = out_dir / "frame_02.jpg"
        f1.write_bytes(b"\xff\xd8\xff" + b"1" * 100)
        f2.write_bytes(b"\xff\xd8\xff" + b"2" * 100)
        return [f1, f2]

    async def fake_audio(video_path: Path, out_path: Path, **kwargs: Any) -> Path:
        out_path.write_bytes(b"ID3" + b"A" * 200)
        return out_path

    monkeypatch.setattr("douyin_watch.media.understand.compress_for_native_video", fake_compress)
    monkeypatch.setattr("douyin_watch.media.understand.extract_hybrid_keyframes", fake_keyframes)
    monkeypatch.setattr("douyin_watch.media.understand.extract_audio_track", fake_audio)

    # Provider 1: dead gemini-3.8-flash returning 400 model_not_found
    async def dead_gen(**kwargs: Any) -> Any:
        raise RuntimeError("400 model_not_found: unknown provider for model gemini-3.8-flash")

    dead_prov = _FakeGeminiProvider("杂活哈基米/gemini-3.8-flash", "gemini-3.8-flash", generate_fn=dead_gen)

    # Provider 2: live gemini-4-hydrogen rejecting native MP4 on relay upstream
    async def relay_reject_mp4(**kwargs: Any) -> Any:
        raise RuntimeError("400 Invalid image input: Unsupported MIME type: video/mp4")

    live_prov = _FakeGeminiProvider("gemini/gemini-4-hydrogen", "gemini-4-hydrogen", generate_fn=relay_reject_mp4)
    text_only = _FakeTextOnlyProvider("text/plain-only")

    async def fake_llm_generate(**kwargs: Any) -> _FakeLLMResp:
        pid = kwargs["chat_provider_id"]
        assert pid != "text/plain-only", "Text-only provider must never receive images!"
        assert pid != "杂活哈基米/gemini-3.8-flash", "Dead model_not_found provider must be skipped!"
        if kwargs.get("audio_urls"):
            raise RuntimeError("400 Invalid image input: Unsupported MIME type: audio/mp3")
        return _FakeLLMResp(completion_text=_good_json_payload("关键帧降级成功"), usage=_FakeUsage(2255))

    ctx = _FakeContext(
        [dead_prov, text_only, live_prov],
        active=dead_prov,
        llm_generate_fn=fake_llm_generate,
    )
    engine = VideoUnderstandingEngine(ctx, WatchConfig(enable_native_video=True))
    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)

    assert digest.mode_used == "keyframes_only"
    assert digest.provider_id == "gemini/gemini-4-hydrogen"
    assert digest.confidence == "medium"
    assert "粉色头发女生" in digest.summary
    assert any("粉发女生" in h for h in digest.visual_highlights)
    # Verify Tier 2 (audio) was tried and then Tier 3 (JPEG only) succeeded.
    assert len(ctx.calls) == 2
    assert "audio_urls" in ctx.calls[0]
    assert "audio_urls" not in ctx.calls[1]


@pytest.mark.asyncio
async def test_track0_note_and_stt_fallback_and_refusal_retry_and_tier4_metadata_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img1 = tmp_path / "1.jpg"
    img2 = tmp_path / "2.jpg"
    img1.write_bytes(b"\xff\xd8\xff" + b"A" * 100)
    img2.write_bytes(b"\xff\xd8\xff" + b"B" * 100)

    p1 = _FakeGeminiProvider("p1", "m1", modalities=["text", "image"])
    p2 = _FakeGeminiProvider("p2", "m2", modalities=["text", "image"])

    # 1. Track 0 Note: p1 refuses -> automatically retries p2 and succeeds
    async def note_llm(**kwargs: Any) -> _FakeLLMResp:
        if kwargs["chat_provider_id"] == "p1":
            return _FakeLLMResp(completion_text="抱歉，我无法看到图片内容。")
        return _FakeLLMResp(completion_text=_good_json_payload("图文解读"), usage=_FakeUsage(800))

    ctx_note = _FakeContext([p1, p2], active=p1, llm_generate_fn=note_llm)
    engine_note = VideoUnderstandingEngine(ctx_note, WatchConfig())
    note_digest = await engine_note.understand(
        _sample_note_media(), local_image_paths=[img1, img2]
    )
    assert note_digest.mode_used == "note_images"
    assert note_digest.provider_id == "p2"
    assert note_digest.confidence == "high"

    # 2. Tier 3 with AstrBot STT when provider lacks audio modality
    fake_mp4 = tmp_path / "stt.mp4"
    fake_mp4.write_bytes(b"MP4" * 200)

    async def fake_keyframes(video_path: Path, out_dir: Path, **kwargs: Any) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        f1 = out_dir / "f1.jpg"
        f1.write_bytes(b"\xff\xd8\xff" + b"Z" * 100)
        return [f1]

    async def fake_audio(video_path: Path, out_path: Path, **kwargs: Any) -> Path:
        out_path.write_bytes(b"ID3" + b"S" * 100)
        return out_path

    monkeypatch.setattr("douyin_watch.media.understand.extract_hybrid_keyframes", fake_keyframes)
    monkeypatch.setattr("douyin_watch.media.understand.extract_audio_track", fake_audio)

    async def stt_llm(**kwargs: Any) -> _FakeLLMResp:
        assert "[语音转写]：大家好今天分享胶片调色" in kwargs["prompt"]
        return _FakeLLMResp(completion_text=_good_json_payload("STT辅助"), usage=_FakeUsage(950))

    ctx_stt = _FakeContext(
        [p1],
        active=p1,
        llm_generate_fn=stt_llm,
        stt=_FakeSTT("大家好今天分享胶片调色"),
    )
    engine_stt = VideoUnderstandingEngine(
        ctx_stt, WatchConfig(enable_native_video=False, use_stt_fallback=True)
    )
    stt_digest = await engine_stt.understand(_sample_video_media(), local_video_path=fake_mp4)
    assert stt_digest.mode_used == "keyframes_stt"
    assert stt_digest.confidence == "high"

    # 3. Tier 4 metadata_only when download fails / no video file
    meta_digest = await engine_stt.understand(_sample_video_media())
    assert meta_digest.mode_used == "metadata_only"
    assert meta_digest.confidence == "metadata_only"
    assert meta_digest.visual_highlights == []
    assert "摄影小馆" in meta_digest.summary


def test_parse_digest_response_handles_markdown_fences_and_plain_text() -> None:
    media = _sample_video_media()
    fenced = "```json\n" + _good_json_payload("围栏JSON") + "\n```"
    d1 = parse_digest_response(
        fenced,
        media,
        mode_used="keyframes_only",
        confidence="medium",
        analysis_depth="standard",
        provider_id="p1",
    )
    assert "围栏JSON" in d1.summary
    assert len(d1.visual_highlights) == 1

    d2 = parse_digest_response(
        "这是一段非JSON的自然语言视频总结，展示了温暖人像。",
        media,
        mode_used="keyframes_only",
        confidence="medium",
        analysis_depth="lean",
        provider_id="p1",
    )
    assert "温暖人像" in d2.summary
    assert "氛围感" in d2.tags


@pytest.mark.asyncio
async def test_frames_overrides_and_disable_native_audio_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "override.mp4"
    fake_mp4.write_bytes(b"MP4" * 200)
    captured_kf_kwargs: dict[str, Any] = {}
    audio_called = False

    async def fake_keyframes(video_path: Path, out_dir: Path, **kwargs: Any) -> list[Path]:
        captured_kf_kwargs.update(kwargs)
        out_dir.mkdir(parents=True, exist_ok=True)
        f1 = out_dir / "f1.jpg"
        f1.write_bytes(b"\xff\xd8\xff" + b"K" * 100)
        return [f1]

    async def fake_audio(video_path: Path, out_path: Path, **kwargs: Any) -> Path:
        nonlocal audio_called
        audio_called = True
        out_path.write_bytes(b"ID3" + b"A" * 100)
        return out_path

    monkeypatch.setattr("douyin_watch.media.understand.extract_hybrid_keyframes", fake_keyframes)
    monkeypatch.setattr("douyin_watch.media.understand.extract_audio_track", fake_audio)

    prov = _FakeGeminiProvider(
        "gemini/gemini-4-hydrogen",
        "gemini-4-hydrogen",
        modalities=["text", "image", "audio"],
    )

    async def fake_llm(**kwargs: Any) -> _FakeLLMResp:
        assert "audio_urls" not in kwargs, "Tier 2 audio must be skipped when enable_native_audio=False"
        return _FakeLLMResp(completion_text=_good_json_payload("覆盖参数"), usage=_FakeUsage(900))

    ctx = _FakeContext([prov], active=prov, llm_generate_fn=fake_llm)
    cfg = WatchConfig(
        enable_native_video=False,
        enable_native_audio=False,
        use_stt_fallback=False,
        frames_target=5,
        frame_max_edge=640,
    )
    engine = VideoUnderstandingEngine(ctx, cfg)
    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)

    assert digest.mode_used == "keyframes_only"
    assert captured_kf_kwargs["target_frames"] == 5
    assert captured_kf_kwargs["max_edge"] == 640
    assert audio_called is False
    assert len(ctx.calls) == 1


# ------------------------------------------------------------------
# v0.2.1 Streaming Native Video & Dual-Layer Timeout Defense Tests
# ------------------------------------------------------------------


class _TrackedAsyncStream:
    """Async iterator that records aclose()/close() calls cleanly."""

    def __init__(self, gen_factory: Any) -> None:
        self._gen = gen_factory()
        self.closed = False

    def __aiter__(self) -> _TrackedAsyncStream:
        return self

    async def __anext__(self) -> Any:
        return await self._gen.__anext__()

    async def aclose(self) -> None:
        self.closed = True
        await self._gen.aclose()

    async def close(self) -> None:
        await self.aclose()


class _FakeGeminiStreamProvider(_FakeGeminiProvider):
    def __init__(
        self,
        pid: str,
        model: str,
        *,
        stream_fn: Any = None,
        generate_fn: Any = None,
        modalities: list[str] | None = None,
    ) -> None:
        super().__init__(pid, model, modalities=modalities, generate_fn=generate_fn)
        self.stream_calls = 0
        self.non_stream_calls = 0

        async def _wrapped_generate(**kwargs: Any) -> Any:
            self.non_stream_calls += 1
            return await generate_fn(**kwargs)

        def _wrapped_stream(**kwargs: Any) -> Any:
            self.stream_calls += 1
            return stream_fn(**kwargs)

        self.client.models.generate_content = _wrapped_generate
        if stream_fn is not None:
            self.client.models.generate_content_stream = _wrapped_stream


class _FakeOpenAICompatVideoProvider:
    def __init__(self, pid: str, model: str, *, create_fn: Any) -> None:
        self._pid = pid
        self._model = model
        self.provider_config = {
            "id": pid,
            "type": "openai_chat_completion",
            "model": model,
            "modalities": ["text", "image"],
        }
        self.create_calls: list[dict[str, Any]] = []

        class _Completions:
            async def create(inner_self, **kwargs: Any) -> Any:
                self.create_calls.append(dict(kwargs))
                return await create_fn(**kwargs)

        class _Chat:
            completions = _Completions()

        class _Client:
            chat = _Chat()

        self.client = _Client()

    def meta(self) -> _FakeMeta:
        return _FakeMeta(id=self._pid, type="openai_chat_completion")

    def get_model(self) -> str:
        return self._model


def _gemini_chunk(
    *,
    visible: str = "",
    thought: str = "",
    finish_reason: str | None = None,
    total_tokens: int = 0,
) -> Any:
    parts: list[Any] = []
    if thought:
        parts.append(pytypes.SimpleNamespace(text=thought, thought=True))
    if visible:
        parts.append(pytypes.SimpleNamespace(text=visible, thought=False))
    cand = pytypes.SimpleNamespace(
        finish_reason=finish_reason,
        content=pytypes.SimpleNamespace(parts=parts),
    )
    usage = (
        pytypes.SimpleNamespace(total_token_count=total_tokens)
        if total_tokens > 0
        else None
    )
    return pytypes.SimpleNamespace(candidates=[cand], usage_metadata=usage)


def _openai_chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    total_tokens: int = 0,
) -> Any:
    delta = pytypes.SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
    )
    choices = [pytypes.SimpleNamespace(delta=delta)] if (content is not None or reasoning_content is not None) else []
    usage = pytypes.SimpleNamespace(total_tokens=total_tokens) if total_tokens > 0 else None
    return pytypes.SimpleNamespace(choices=choices, usage=usage)


def test_watch_config_streaming_fields_and_clamp() -> None:
    cfg_nested = WatchConfig.from_mapping(
        {
            "understanding": {
                "stream_native_video": False,
                "stream_chunk_idle_timeout_s": 0.5,
            }
        }
    )
    assert cfg_nested.stream_native_video is False
    assert cfg_nested.stream_chunk_idle_timeout_s == 2.0  # clamped >= 2.0

    cfg_flat = WatchConfig.from_mapping(
        {
            "stream_native_video": True,
            "stream_chunk_idle_timeout_s": 18,
        }
    )
    assert cfg_flat.stream_native_video is True
    assert cfg_flat.stream_chunk_idle_timeout_s == 18.0


@pytest.mark.asyncio
async def test_gemini_native_video_stream_multi_chunk_thinking_and_aclose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "stream.mp4"
    fake_mp4.write_bytes(b"MP4" * 200)

    async def fake_compress(src: Path, dst: Path, **kwargs: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr("douyin_watch.media.understand.compress_for_native_video", fake_compress)

    payload = _good_json_payload("流式原生视频")
    mid = len(payload) // 2
    tracked_streams: list[_TrackedAsyncStream] = []

    # Real google-genai `client.aio.models.generate_content_stream` is awaitable returning an async iterator.
    async def fake_stream_awaitable(**kwargs: Any) -> _TrackedAsyncStream:
        async def _gen():
            yield _gemini_chunk(thought="先思考视频里的构图和色调")
            yield _gemini_chunk(visible=payload[:mid])
            yield _gemini_chunk(visible=payload[mid:], finish_reason="STOP", total_tokens=1640)

        stream = _TrackedAsyncStream(_gen)
        tracked_streams.append(stream)
        return stream

    prov = _FakeGeminiStreamProvider(
        "gemini/gemini-3.6-flash",
        "gemini-3.6-flash",
        stream_fn=fake_stream_awaitable,
    )
    ctx = _FakeContext([prov], active=prov)
    engine = VideoUnderstandingEngine(
        ctx, WatchConfig(enable_native_video=True, stream_native_video=True)
    )
    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)

    assert digest.mode_used == "native_video_gemini"
    assert digest.confidence == "high"
    assert digest.tokens_est == 1640
    assert "流式原生视频" in digest.summary
    assert "先思考" not in digest.summary
    assert prov.stream_calls == 1 and prov.non_stream_calls == 0
    assert len(tracked_streams) == 1 and tracked_streams[0].closed is True


@pytest.mark.asyncio
async def test_openai_compat_video_stream_ignores_reasoning_and_no_stream_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_mp4 = tmp_path / "oai.mp4"
    fake_mp4.write_bytes(b"MP4" * 200)

    async def fake_compress(src: Path, dst: Path, **kwargs: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr("douyin_watch.media.understand.compress_for_native_video", fake_compress)

    payload = _good_json_payload("OpenAI流式")
    mid = len(payload) // 2
    tracked_streams: list[_TrackedAsyncStream] = []

    async def fake_create(**kwargs: Any) -> Any:
        assert "stream_options" not in kwargs, "Must NOT send stream_options to relays!"
        assert kwargs.get("stream") is True

        async def _gen():
            yield _openai_chunk(reasoning_content="内部推理过程不要输出")
            yield _openai_chunk(content=payload[:mid])
            yield _openai_chunk(content=payload[mid:], total_tokens=1420)

        stream = _TrackedAsyncStream(_gen)
        tracked_streams.append(stream)
        return stream

    prov = _FakeOpenAICompatVideoProvider("relay/oai-video", "oai-vl", create_fn=fake_create)
    ctx = _FakeContext([prov], active=prov)
    engine = VideoUnderstandingEngine(
        ctx, WatchConfig(enable_native_video=True, stream_native_video=True)
    )
    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)

    assert digest.mode_used == "native_video_openai"
    assert digest.confidence == "high"
    assert digest.tokens_est == 1420
    assert "OpenAI流式" in digest.summary
    assert "内部推理" not in digest.summary
    assert len(tracked_streams) == 1 and tracked_streams[0].closed is True


@pytest.mark.asyncio
async def test_mid_stream_stall_triggers_chunk_idle_timeout_closes_stream_and_cascades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "stall.mp4"
    fake_mp4.write_bytes(b"MP4" * 200)

    async def fake_compress(src: Path, dst: Path, **kwargs: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    async def fake_keyframes(video_path: Path, out_dir: Path, **kwargs: Any) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        f1 = out_dir / "f1.jpg"
        f1.write_bytes(b"\xff\xd8\xff" + b"S" * 100)
        return [f1]

    monkeypatch.setattr("douyin_watch.media.understand.compress_for_native_video", fake_compress)
    monkeypatch.setattr("douyin_watch.media.understand.extract_hybrid_keyframes", fake_keyframes)

    tracked: list[_TrackedAsyncStream] = []

    async def stalling_stream(**kwargs: Any) -> _TrackedAsyncStream:
        async def _gen():
            yield _gemini_chunk(thought="chunk 1 arrived ok")
            await asyncio.sleep(10.0)  # Stall mid-stream!
            yield _gemini_chunk(visible="never reached")

        st = _TrackedAsyncStream(_gen)
        tracked.append(st)
        return st

    stalled_prov = _FakeGeminiStreamProvider(
        "gemini/stalled", "gemini-3.6-flash", stream_fn=stalling_stream
    )

    async def fallback_vlm(**kwargs: Any) -> _FakeLLMResp:
        return _FakeLLMResp(completion_text=_good_json_payload("断流降级成功"), usage=_FakeUsage(888))

    ctx = _FakeContext([stalled_prov], active=stalled_prov, llm_generate_fn=fallback_vlm)
    cfg = WatchConfig(
        enable_native_video=True,
        enable_native_audio=False,
        use_stt_fallback=False,
        stream_native_video=True,
        stream_chunk_idle_timeout_s=0.12,
        llm_timeout_s=2.0,
    )
    engine = VideoUnderstandingEngine(ctx, cfg)

    # First directly verify exact TimeoutError message distinguishes chunk_idle_timeout
    with pytest.raises(TimeoutError, match="chunk_idle_timeout"):
        await engine._call_gemini_native_video(
            stalled_prov, b"MP4", "prompt", max_output_tokens=4096
        )
    assert tracked[-1].closed is True

    # Full understand() cascades promptly (<1.0s) to Tier 3 keyframes_only!
    t0 = time.monotonic()
    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0, f"Expected prompt chunk-idle abort & cascade, took {elapsed:.2f}s"
    assert digest.mode_used == "keyframes_only"
    assert "断流降级成功" in digest.summary
    assert all(s.closed for s in tracked)


@pytest.mark.asyncio
async def test_slow_drip_stream_aborts_at_total_timeout_closes_stream_and_cascades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "drip.mp4"
    fake_mp4.write_bytes(b"MP4" * 200)

    async def fake_compress(src: Path, dst: Path, **kwargs: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    async def fake_keyframes(video_path: Path, out_dir: Path, **kwargs: Any) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        f1 = out_dir / "f1.jpg"
        f1.write_bytes(b"\xff\xd8\xff" + b"D" * 100)
        return [f1]

    monkeypatch.setattr("douyin_watch.media.understand.compress_for_native_video", fake_compress)
    monkeypatch.setattr("douyin_watch.media.understand.extract_hybrid_keyframes", fake_keyframes)

    tracked: list[_TrackedAsyncStream] = []

    # Direct async-iterator (non-awaitable) trickling chunks every 0.06s (< 0.15s idle cap!)
    def slow_drip_stream(**kwargs: Any) -> _TrackedAsyncStream:
        async def _gen():
            for i in range(50):
                await asyncio.sleep(0.06)
                yield _gemini_chunk(thought=f"drip {i}")

        st = _TrackedAsyncStream(_gen)
        tracked.append(st)
        return st

    drip_prov = _FakeGeminiStreamProvider(
        "gemini/drip", "gemini-3.6-flash", stream_fn=slow_drip_stream
    )

    async def fallback_vlm(**kwargs: Any) -> _FakeLLMResp:
        return _FakeLLMResp(completion_text=_good_json_payload("总超时降级成功"), usage=_FakeUsage(777))

    ctx = _FakeContext([drip_prov], active=drip_prov, llm_generate_fn=fallback_vlm)
    cfg = WatchConfig(
        enable_native_video=True,
        enable_native_audio=False,
        use_stt_fallback=False,
        stream_native_video=True,
        stream_chunk_idle_timeout_s=0.20,
        llm_timeout_s=0.30,
    )
    engine = VideoUnderstandingEngine(ctx, cfg)

    with pytest.raises(TimeoutError, match="total_timeout"):
        await engine._call_gemini_native_video(
            drip_prov, b"MP4", "prompt", max_output_tokens=4096
        )
    assert tracked[-1].closed is True

    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)
    assert digest.mode_used == "keyframes_only"
    assert "总超时降级成功" in digest.summary
    assert all(s.closed for s in tracked)


@pytest.mark.asyncio
async def test_stream_native_video_false_uses_non_streaming_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_google_genai(monkeypatch)
    fake_mp4 = tmp_path / "nonstream.mp4"
    fake_mp4.write_bytes(b"MP4" * 200)

    async def fake_compress(src: Path, dst: Path, **kwargs: Any) -> Path:
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr("douyin_watch.media.understand.compress_for_native_video", fake_compress)

    async def should_not_stream(**kwargs: Any) -> Any:
        raise AssertionError("generate_content_stream must NOT be called when stream_native_video=False")

    async def non_stream_gen(**kwargs: Any) -> Any:
        cand = pytypes.SimpleNamespace(
            finish_reason="STOP",
            content=pytypes.SimpleNamespace(
                parts=[pytypes.SimpleNamespace(text=_good_json_payload("非流式直连"), thought=False)]
            ),
        )
        return pytypes.SimpleNamespace(
            candidates=[cand],
            usage_metadata=pytypes.SimpleNamespace(prompt_token_count=500, candidates_token_count=150),
        )

    prov = _FakeGeminiStreamProvider(
        "gemini/nonstream",
        "gemini-4-hydrogen",
        stream_fn=should_not_stream,
        generate_fn=non_stream_gen,
    )
    ctx = _FakeContext([prov], active=prov)
    engine = VideoUnderstandingEngine(
        ctx, WatchConfig(enable_native_video=True, stream_native_video=False)
    )
    digest = await engine.understand(_sample_video_media(), local_video_path=fake_mp4)

    assert digest.mode_used == "native_video_gemini"
    assert "非流式直连" in digest.summary
    assert prov.stream_calls == 0 and prov.non_stream_calls == 1

    # Also verify OpenAI-compat uses stream=False when stream_native_video=False
    async def oai_nonstream_create(**kwargs: Any) -> Any:
        assert kwargs.get("stream") is False
        msg = pytypes.SimpleNamespace(content=_good_json_payload("OAI非流式"))
        return pytypes.SimpleNamespace(
            choices=[pytypes.SimpleNamespace(message=msg)],
            usage=pytypes.SimpleNamespace(total_tokens=600),
        )

    oai_prov = _FakeOpenAICompatVideoProvider("oai/nonstream", "oai-vl", create_fn=oai_nonstream_create)
    ctx_oai = _FakeContext([oai_prov], active=oai_prov)
    engine_oai = VideoUnderstandingEngine(
        ctx_oai, WatchConfig(enable_native_video=True, stream_native_video=False)
    )
    digest_oai = await engine_oai.understand(_sample_video_media(), local_video_path=fake_mp4)
    assert digest_oai.mode_used == "native_video_openai"
    assert "OAI非流式" in digest_oai.summary
