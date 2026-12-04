"""Async FFmpeg/FFprobe media extraction, compression, hybrid keyframes, and audio utilities."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import shutil
import tempfile
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger(__name__)

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


class MediaExtractionError(Exception):
    """Base error for FFmpeg/FFprobe media extraction failures."""


class FFmpegNotFoundError(MediaExtractionError):
    """Raised when ffmpeg or ffprobe cannot be found."""


@dataclass(slots=True)
class VideoProbeInfo:
    """Structured ffprobe metadata for a local video file."""

    duration_s: float = 0.0
    size_bytes: int = 0
    width: int = 0
    height: int = 0
    has_video: bool = False
    has_audio: bool = False
    video_codec: str = ""
    audio_codec: str = ""
    bitrate_bps: int = 0


def find_ffmpeg_tools(
    ffmpeg_path: str = "",
    ffprobe_path: str = "",
) -> tuple[str | None, str | None]:
    """Locate ffmpeg and ffprobe binaries from explicit config or system PATH."""
    ffmpeg_bin: str | None = None
    if ffmpeg_path and Path(ffmpeg_path).is_file():
        ffmpeg_bin = str(Path(ffmpeg_path))
    else:
        ffmpeg_bin = shutil.which("ffmpeg")

    ffprobe_bin: str | None = None
    if ffprobe_path and Path(ffprobe_path).is_file():
        ffprobe_bin = str(Path(ffprobe_path))
    else:
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin is None and ffmpeg_bin is not None:
            sibling = Path(ffmpeg_bin).with_name(
                "ffprobe.exe" if ffmpeg_bin.lower().endswith(".exe") else "ffprobe"
            )
            if sibling.is_file():
                ffprobe_bin = str(sibling)

    return ffmpeg_bin, ffprobe_bin


@contextmanager
def media_workdir(
    base_dir: str | Path | None = None,
    *,
    prefix: str = "dywatch_",
) -> Iterator[Path]:
    """Create a temporary media working directory and unconditionally remove it on exit."""
    root: str | None = None
    if base_dir:
        base_path = Path(base_dir)
        base_path.mkdir(parents=True, exist_ok=True)
        root = str(base_path)
    work_path = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    try:
        yield work_path
    finally:
        shutil.rmtree(work_path, ignore_errors=True)


@asynccontextmanager
async def async_media_workdir(
    base_dir: str | Path | None = None,
    *,
    prefix: str = "dywatch_",
) -> AsyncIterator[Path]:
    """Async context-managed temporary workdir ensuring zero stray MP4s/frames on disk."""
    with media_workdir(base_dir=base_dir, prefix=prefix) as work_path:
        yield work_path


async def _run_subprocess(
    cmd: list[str],
    *,
    timeout_s: float = 30.0,
) -> tuple[int, bytes, bytes]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError as exc:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except Exception:
            pass
        raise MediaExtractionError(
            f"Subprocess timed out after {timeout_s:.1f}s: {cmd[0]}"
        ) from exc
    return proc.returncode or 0, stdout, stderr


def _require_ffprobe(ffprobe_bin: str = "") -> str:
    _, found = find_ffmpeg_tools("", ffprobe_bin)
    if not found:
        raise FFmpegNotFoundError("ffprobe executable not found in config or PATH")
    return found


def _require_ffmpeg(ffmpeg_bin: str = "") -> str:
    found, _ = find_ffmpeg_tools(ffmpeg_bin, "")
    if not found:
        raise FFmpegNotFoundError("ffmpeg executable not found in config or PATH")
    return found


async def probe_video(
    path: str | Path,
    *,
    ffprobe_bin: str = "",
    timeout_s: float = 15.0,
) -> VideoProbeInfo:
    """Inspect video duration, dimensions, codecs, size, and audio presence via ffprobe."""
    file_path = Path(path)
    if not file_path.is_file():
        raise MediaExtractionError(f"Video file does not exist: {file_path}")
    binary = _require_ffprobe(ffprobe_bin)
    cmd = [
        binary,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(file_path),
    ]
    rc, stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
    if rc != 0:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        raise MediaExtractionError(f"ffprobe failed (rc={rc}): {err_text[:300]}")

    try:
        data = json.loads(stdout.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise MediaExtractionError(f"ffprobe returned invalid JSON: {exc}") from exc

    fmt: dict[str, Any] = data.get("format") or {}
    streams: list[dict[str, Any]] = data.get("streams") or []

    info = VideoProbeInfo(size_bytes=file_path.stat().st_size)
    try:
        info.duration_s = max(0.0, float(fmt.get("duration") or 0.0))
    except (TypeError, ValueError):
        info.duration_s = 0.0
    try:
        info.bitrate_bps = max(0, int(fmt.get("bit_rate") or 0))
    except (TypeError, ValueError):
        info.bitrate_bps = 0

    for stream in streams:
        codec_type = str(stream.get("codec_type") or "").lower()
        if codec_type == "video" and not info.has_video:
            info.has_video = True
            info.video_codec = str(stream.get("codec_name") or "").lower()
            try:
                info.width = int(stream.get("width") or 0)
                info.height = int(stream.get("height") or 0)
            except (TypeError, ValueError):
                pass
            if info.duration_s <= 0.0:
                try:
                    info.duration_s = max(0.0, float(stream.get("duration") or 0.0))
                except (TypeError, ValueError):
                    pass
        elif codec_type == "audio" and not info.has_audio:
            info.has_audio = True
            info.audio_codec = str(stream.get("codec_name") or "").lower()

    return info


async def compress_for_native_video(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    target_bytes: int = 9_500_000,
    max_duration_s: float = 120.0,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 90.0,
) -> Path:
    """Scale/re-encode MP4 cleanly if larger than target_bytes or longer than max_duration_s."""
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise MediaExtractionError(f"Source video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    needs_trim = probe.duration_s > max_duration_s > 0
    needs_shrink = probe.size_bytes > target_bytes > 0
    is_mp4_h264 = src.suffix.lower() == ".mp4" and probe.video_codec in ("h264", "avc1", "")

    if not needs_trim and not needs_shrink and is_mp4_h264:
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst

    binary = _require_ffmpeg(ffmpeg_bin)
    eff_duration = (
        min(probe.duration_s, max_duration_s)
        if probe.duration_s > 0
        else max_duration_s
    )
    eff_duration = max(1.0, eff_duration)
    audio_bps = 48_000 if probe.has_audio else 0

    passes = [
        (0.84, 720, "28"),
        (0.68, 480, "32"),
    ]
    last_stderr = ""
    for safety_factor, max_dim, crf in passes:
        target_total_bps = int((target_bytes * 8 * safety_factor) / eff_duration)
        video_bps = max(140_000, min(1_800_000, target_total_bps - audio_bps))
        max_edge = max_dim if video_bps >= 420_000 else min(max_dim, 540)
        scale_filter = (
            f"scale='if(gt(iw,ih),min(iw,{max_edge}),-2)':"
            f"'if(gt(iw,ih),-2,min(ih,{max_edge}))'"
        )
        cmd: list[str] = [
            binary,
            "-y",
            "-i",
            str(src),
        ]
        if max_duration_s > 0:
            cmd.extend(["-t", f"{max_duration_s:.2f}"])
        cmd.extend(
            [
                "-vf",
                scale_filter,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                crf,
                "-maxrate",
                f"{video_bps}",
                "-bufsize",
                f"{video_bps * 2}",
                "-movflags",
                "+faststart",
            ]
        )
        if probe.has_audio:
            cmd.extend(["-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "48k"])
        else:
            cmd.append("-an")
        cmd.append(str(dst))

        rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
        last_stderr = stderr.decode("utf-8", errors="replace").strip()
        if rc != 0 or not dst.is_file() or dst.stat().st_size == 0:
            continue
        if dst.stat().st_size <= target_bytes:
            return dst

    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    raise MediaExtractionError(
        f"Failed to compress video {src.name}: {last_stderr[:300]}"
    )


def plan_hybrid_timestamps(
    duration_s: float,
    *,
    target_frames: int = 8,
    scene_timestamps: list[float] | None = None,
) -> list[float]:
    """Combine mandatory first/last frames + scene cuts + uniform sampling.

    Guarantees well-spaced coverage even on smooth/static videos where scene detection
    yields 0 timestamps.
    """
    n = max(1, int(target_frames))
    dur = max(0.0, float(duration_s))
    if dur <= 0.4 or n == 1:
        return [round(min(0.1, dur * 0.25), 3)]

    first_ts = round(min(0.25, dur * 0.05), 3)
    last_ts = round(max(first_ts + 0.1, dur - min(0.35, dur * 0.05)), 3)
    if last_ts >= dur:
        last_ts = round(max(0.0, dur - 0.05), 3)

    selected: list[float] = [first_ts]
    if n >= 2 and last_ts > first_ts:
        selected.append(last_ts)

    if n <= 2:
        return sorted(selected)

    min_gap = max(0.3, dur / (n * 2.4))

    def _is_far_enough(ts: float) -> bool:
        return all(abs(ts - existing) >= min_gap for existing in selected)

    # Reserve at least half of middle slots for uniform coverage so clustered scene cuts
    # cannot starve the rest of the timeline.
    middle_slots = n - len(selected)
    max_scene_budget = max(1, middle_slots // 2)
    scene_added = 0
    for raw_ts in sorted(scene_timestamps or ()):
        ts = round(float(raw_ts), 3)
        if first_ts < ts < last_ts and _is_far_enough(ts):
            selected.append(ts)
            scene_added += 1
            if scene_added >= max_scene_budget or len(selected) >= n:
                break

    # Fill remaining slots via uniform sampling across [first_ts, last_ts].
    remaining = n - len(selected)
    if remaining > 0:
        span = last_ts - first_ts
        step = span / (remaining + 1)
        for idx in range(1, remaining + 1):
            ts = round(first_ts + step * idx, 3)
            if _is_far_enough(ts):
                selected.append(ts)

    # If min_gap rejected a uniform slot due to a nearby scene cut, split largest intervals.
    while len(selected) < n:
        selected.sort()
        best_gap = -1.0
        best_mid = None
        for a, b in zip(selected, selected[1:]):
            gap = b - a
            if gap > best_gap:
                best_gap = gap
                best_mid = round((a + b) / 2.0, 3)
        if best_mid is None or best_gap < 0.05 or best_mid in selected:
            break
        selected.append(best_mid)

    return sorted(selected[:n])


async def detect_scene_timestamps(
    video_path: str | Path,
    *,
    threshold: float = 0.28,
    max_scenes: int = 16,
    ffmpeg_bin: str = "",
    timeout_s: float = 20.0,
) -> list[float]:
    """Detect scene-change timestamps via FFmpeg select+showinfo (best-effort, non-fatal)."""
    binary = _require_ffmpeg(ffmpeg_bin)
    cmd = [
        binary,
        "-hide_banner",
        "-i",
        str(video_path),
        "-vf",
        f"select='gt(scene,{threshold:.2f})',showinfo",
        "-vsync",
        "vfr",
        "-f",
        "null",
        "-",
    ]
    try:
        rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
    except MediaExtractionError as exc:
        logger.debug("Scene detection skipped (%s)", exc)
        return []
    if rc != 0:
        return []
    text = stderr.decode("utf-8", errors="replace")
    timestamps: list[float] = []
    for match in _PTS_TIME_RE.finditer(text):
        try:
            ts = float(match.group(1))
        except ValueError:
            continue
        timestamps.append(ts)
        if len(timestamps) >= max_scenes:
            break
    return timestamps


def build_contact_sheet(
    frame_paths: list[Path],
    out_path: str | Path,
    *,
    labels: list[str] | None = None,
    tile_max_edge: int = 480,
    jpeg_quality: int = 85,
) -> Path:
    """Tile extracted frames into a labeled 2x2 or 3x3 Pillow contact sheet JPEG."""
    if not frame_paths:
        raise MediaExtractionError("Cannot build contact sheet from 0 frames")

    count = len(frame_paths)
    cols = 2 if count <= 4 else 3 if count <= 9 else 4
    rows = math.ceil(count / cols)
    pad = 8
    header_h = 22

    loaded: list[Image.Image] = []
    try:
        for fp in frame_paths:
            with Image.open(fp) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((tile_max_edge, tile_max_edge), Image.Resampling.LANCZOS)
                loaded.append(rgb)

        tile_w = max(im.width for im in loaded)
        tile_h = max(im.height for im in loaded)
        cell_h = tile_h + header_h

        canvas_w = cols * tile_w + (cols + 1) * pad
        canvas_h = rows * cell_h + (rows + 1) * pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 18, 22))
        draw = ImageDraw.Draw(canvas)

        for idx, im in enumerate(loaded):
            row = idx // cols
            col = idx % cols
            x0 = pad + col * (tile_w + pad)
            y0 = pad + row * (cell_h + pad)
            label = (
                labels[idx]
                if labels and idx < len(labels)
                else f"F{idx + 1}"
            )
            draw.rectangle(
                [x0, y0, x0 + tile_w, y0 + header_h], fill=(32, 34, 42)
            )
            draw.text((x0 + 6, y0 + 4), label, fill=(240, 240, 245))
            fitted = ImageOps.pad(
                im, (tile_w, tile_h), color=(10, 10, 12), centering=(0.5, 0.5)
            )
            canvas.paste(fitted, (x0, y0 + header_h))

        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(dst, format="JPEG", quality=jpeg_quality, optimize=True)
        return dst
    finally:
        for im in loaded:
            try:
                im.close()
            except Exception:
                pass


async def extract_hybrid_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    target_frames: int = 8,
    max_edge: int = 768,
    contact_sheet: bool = False,
    scene_threshold: float = 0.28,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 45.0,
) -> list[Path]:
    """Extract keyframes using uniform + scene-change + mandatory first/last frame.

    Optionally tiles them into a single labeled contact sheet for `lean` depth.
    """
    src = Path(video_path)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    binary = _require_ffmpeg(ffmpeg_bin)

    scene_ts: list[float] = []
    if probe.duration_s >= 2.0 and target_frames > 2:
        scene_ts = await detect_scene_timestamps(
            src,
            threshold=scene_threshold,
            ffmpeg_bin=binary,
            timeout_s=min(20.0, timeout_s),
        )

    timestamps = plan_hybrid_timestamps(
        probe.duration_s,
        target_frames=target_frames,
        scene_timestamps=scene_ts,
    )

    scale_filter = (
        f"scale='if(gt(iw,ih),min(iw,{max_edge}),-2)':"
        f"'if(gt(iw,ih),-2,min(ih,{max_edge}))'"
    )
    per_frame_timeout = max(8.0, timeout_s / max(1, len(timestamps)))

    extracted: list[Path] = []
    labels: list[str] = []
    for idx, ts in enumerate(timestamps, start=1):
        out_file = target_dir / f"frame_{idx:02d}_t{int(round(ts)):03d}s.jpg"
        cmd = [
            binary,
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-vf",
            scale_filter,
            "-q:v",
            "3",
            str(out_file),
        ]
        rc, _stdout, _stderr = await _run_subprocess(cmd, timeout_s=per_frame_timeout)
        if rc == 0 and out_file.is_file() and out_file.stat().st_size > 0:
            extracted.append(out_file)
            labels.append(f"F{idx} t={ts:.1f}s")

    # Safety net: if fast seek failed on a short/weird container, extract frame 0 directly.
    if not extracted:
        fallback_file = target_dir / "frame_01_t000s.jpg"
        cmd = [
            binary,
            "-y",
            "-i",
            str(src),
            "-frames:v",
            "1",
            "-vf",
            scale_filter,
            "-q:v",
            "3",
            str(fallback_file),
        ]
        rc, _stdout, _stderr = await _run_subprocess(cmd, timeout_s=15.0)
        if rc == 0 and fallback_file.is_file() and fallback_file.stat().st_size > 0:
            extracted.append(fallback_file)
            labels.append("F1 t=0.0s")

    if not extracted:
        raise MediaExtractionError(f"FFmpeg extracted 0 keyframes from {src.name}")

    if contact_sheet and len(extracted) > 1:
        sheet_path = build_contact_sheet(
            extracted,
            target_dir / "contact_sheet.jpg",
            labels=labels,
            tile_max_edge=max(256, min(max_edge, 512)),
        )
        for fp in extracted:
            try:
                fp.unlink(missing_ok=True)
            except OSError:
                pass
        return [sheet_path]

    return extracted


async def extract_audio_track(
    video_path: str | Path,
    out_path: str | Path,
    *,
    max_duration_s: float = 180.0,
    ffmpeg_bin: str = "",
    ffprobe_bin: str = "",
    timeout_s: float = 30.0,
) -> Path | None:
    """Extract a lightweight 16kHz mono 32kbps MP3 audio track, or None if silent."""
    src = Path(video_path)
    dst = Path(out_path)
    probe = await probe_video(src, ffprobe_bin=ffprobe_bin)
    if not probe.has_audio:
        return None

    binary = _require_ffmpeg(ffmpeg_bin)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [
        binary,
        "-y",
        "-i",
        str(src),
    ]
    if max_duration_s > 0:
        cmd.extend(["-t", f"{max_duration_s:.2f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "32k",
            "-f",
            "mp3",
            str(dst),
        ]
    )
    rc, _stdout, stderr = await _run_subprocess(cmd, timeout_s=timeout_s)
    if rc != 0 or not dst.is_file() or dst.stat().st_size < 128:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        logger.debug("Audio extraction failed for %s: %s", src.name, err_text[:200])
        try:
            dst.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    return dst
