"""Unit tests for douyin_watch.media.extractor."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from PIL import Image

from douyin_watch.media.extractor import (
    VideoProbeInfo,
    async_media_workdir,
    build_contact_sheet,
    compress_for_native_video,
    extract_audio_track,
    extract_hybrid_keyframes,
    find_ffmpeg_tools,
    media_workdir,
    plan_hybrid_timestamps,
    probe_video,
)


def test_plan_hybrid_timestamps_guarantees_first_last_and_uniform_fallback() -> None:
    # Smooth video with 0 scene cuts still yields full target_frames + mandatory first & last.
    ts_smooth = plan_hybrid_timestamps(30.0, target_frames=8, scene_timestamps=[])
    assert len(ts_smooth) == 8
    assert ts_smooth == sorted(ts_smooth)
    assert ts_smooth[0] <= 0.3
    assert ts_smooth[-1] >= 29.5

    # Clustered scene cuts cannot starve uniform timeline coverage.
    ts_scenes = plan_hybrid_timestamps(
        40.0,
        target_frames=8,
        scene_timestamps=[5.0, 5.1, 5.2, 12.0, 28.0],
    )
    assert len(ts_scenes) == 8
    assert ts_scenes == sorted(ts_scenes)
    assert any(abs(t - 12.0) < 0.01 for t in ts_scenes)
    assert ts_scenes[0] <= 0.3 and ts_scenes[-1] >= 39.5


def test_build_contact_sheet_creates_labeled_grid(tmp_path: Path) -> None:
    frames: list[Path] = []
    colors = [(220, 60, 60), (60, 200, 60), (60, 90, 220), (220, 200, 60)]
    for idx, color in enumerate(colors, start=1):
        fp = tmp_path / f"f{idx}.jpg"
        Image.new("RGB", (320, 180), color=color).save(fp, format="JPEG")
        frames.append(fp)

    sheet = build_contact_sheet(
        frames,
        tmp_path / "sheet.jpg",
        labels=["F1 t=0.1s", "F2 t=5.0s", "F3 t=10.0s", "F4 t=15.0s"],
        tile_max_edge=320,
    )
    assert sheet.is_file()
    with Image.open(sheet) as im:
        assert im.width > 600 and im.height > 360


def test_media_workdir_cleans_up_on_normal_and_error_exit(tmp_path: Path) -> None:
    captured_path: Path | None = None
    with media_workdir(base_dir=tmp_path) as wd:
        captured_path = wd
        (wd / "temp.mp4").write_bytes(b"12345")
        assert wd.is_dir()
    assert captured_path is not None and not captured_path.exists()

    err_path: Path | None = None
    with pytest.raises(RuntimeError):
        with media_workdir(base_dir=tmp_path) as wd:
            err_path = wd
            (wd / "leak.mp4").write_bytes(b"12345")
            raise RuntimeError("boom")
    assert err_path is not None and not err_path.exists()


@pytest.mark.asyncio
async def test_async_media_workdir_cleanup(tmp_path: Path) -> None:
    created: Path | None = None
    async with async_media_workdir(base_dir=tmp_path) as wd:
        created = wd
        (wd / "frame.jpg").write_bytes(b"abc")
    assert created is not None and not created.exists()


@pytest.mark.asyncio
async def test_extract_audio_returns_none_for_silent_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy = tmp_path / "silent.mp4"
    dummy.write_bytes(b"dummy")

    async def fake_probe(*args, **kwargs) -> VideoProbeInfo:
        return VideoProbeInfo(duration_s=10.0, size_bytes=5, has_video=True, has_audio=False)

    monkeypatch.setattr("douyin_watch.media.extractor.probe_video", fake_probe)
    out = await extract_audio_track(dummy, tmp_path / "out.mp3")
    assert out is None


@pytest.mark.asyncio
async def test_real_ffmpeg_probe_keyframes_contact_sheet_audio_and_compress(
    tmp_path: Path,
) -> None:
    ffmpeg_bin, ffprobe_bin = find_ffmpeg_tools()
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg/ffprobe not available in PATH")

    # Synthesize a tiny 2.5s H.264 + AAC test clip via lavfi.
    sample_mp4 = tmp_path / "synthetic.mp4"
    proc = await asyncio.create_subprocess_exec(
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=2.5:size=320x240:rate=10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2.5",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(sample_mp4),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await proc.communicate()
    assert proc.returncode == 0 and sample_mp4.is_file()

    # 1. Probe
    info = await probe_video(sample_mp4, ffprobe_bin=ffprobe_bin)
    assert info.has_video is True
    assert info.has_audio is True
    assert info.width == 320 and info.height == 240
    assert 2.0 <= info.duration_s <= 3.0

    # 2. Discrete hybrid keyframes
    frames = await extract_hybrid_keyframes(
        sample_mp4,
        tmp_path / "frames_discrete",
        target_frames=4,
        max_edge=256,
        contact_sheet=False,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    assert len(frames) == 4
    assert all(p.is_file() and p.stat().st_size > 200 for p in frames)

    # 3. Contact sheet mode (lean depth)
    sheet_list = await extract_hybrid_keyframes(
        sample_mp4,
        tmp_path / "frames_sheet",
        target_frames=4,
        max_edge=256,
        contact_sheet=True,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    assert len(sheet_list) == 1 and sheet_list[0].name == "contact_sheet.jpg"

    # 4. 16k mono MP3 audio extraction
    audio = await extract_audio_track(
        sample_mp4,
        tmp_path / "track.mp3",
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    assert audio is not None and audio.is_file() and audio.stat().st_size > 500

    # 5. Compress fast-path (already small & short)
    fast_out = await compress_for_native_video(
        sample_mp4,
        tmp_path / "fast_copy.mp4",
        target_bytes=5_000_000,
        max_duration_s=120.0,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    assert fast_out.is_file() and fast_out.stat().st_size == sample_mp4.stat().st_size

    # 6. Compress trim-path (max_duration_s=1.0 forces clean FFmpeg re-encode)
    trim_out = await compress_for_native_video(
        sample_mp4,
        tmp_path / "trimmed.mp4",
        target_bytes=5_000_000,
        max_duration_s=1.0,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    trim_info = await probe_video(trim_out, ffprobe_bin=ffprobe_bin)
    assert trim_info.duration_s <= 1.3
