"""Video discovery and timestamp-preserving frame sampling (PyAV / FFmpeg).

Timestamps are taken from each decoded frame's presentation timestamp (PTS),
relative to the video stream's start time, so `time_s` is seconds from the start
of the supplied MP4 even for variable-frame-rate files or a non-zero start PTS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import av
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def list_videos(folder: str | Path) -> list[tuple[str, Path]]:
    """Return [(video_id, path)] for every video file in `folder`, sorted by id.

    The video ID is the file stem (V1.mp4 -> "V1"), as specified by the task.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Video folder not found: {folder}")
    vids = [(p.stem, p) for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    ids = [v for v, _ in vids]
    dupes = {v for v in ids if ids.count(v) > 1}
    if dupes:
        raise ValueError(f"Duplicate video IDs (same stem, different extension): {sorted(dupes)}")
    if not vids:
        raise FileNotFoundError(f"No video files ({', '.join(sorted(VIDEO_EXTS))}) in {folder}")
    return sorted(vids, key=lambda x: x[0])


@dataclass
class SampledFrame:
    time_s: float      # seconds from the start of the video stream (PTS based)
    frame_idx: int     # index of the frame in decode order
    rgb: np.ndarray    # HxWx3 uint8


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration_s: float
    n_frames_decoded: int


def sample_frames(path: str | Path, fps: float) -> tuple[list[SampledFrame], VideoInfo]:
    """Decode the whole video once and keep the first frame at or after each
    target time on a uniform grid of `fps` samples per second (0, 1/fps, 2/fps, ...).

    Every frame is decoded (H.264 inter-frames need their references anyway); only
    the kept frames are converted to RGB, which is the expensive step.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        tb = float(stream.time_base) if stream.time_base else None
        start_pts = stream.start_time if stream.start_time is not None else None

        step = 1.0 / fps
        next_t = 0.0
        kept: list[SampledFrame] = []
        idx = -1
        last_t = 0.0
        for frame in container.decode(stream):
            idx += 1
            if frame.pts is None or tb is None:
                t = frame.time if frame.time is not None else idx / float(stream.average_rate or 30)
            else:
                t = (frame.pts - (start_pts or 0)) * tb
            last_t = t
            # small tolerance so a frame at exactly k/fps (float jitter) is kept
            if t + 1e-6 >= next_t:
                kept.append(SampledFrame(round(float(t), 3), idx, frame.to_ndarray(format="rgb24")))
                # advance to the next grid point after t (skips grid points inside long gaps)
                while next_t <= t + 1e-6:
                    next_t += step
        rate = float(stream.average_rate) if stream.average_rate else (idx + 1) / max(last_t, 1e-6)
        h, w = (kept[0].rgb.shape[:2]) if kept else (stream.height, stream.width)
        info = VideoInfo(width=w, height=h, fps=rate, duration_s=round(last_t + 1.0 / rate, 3), n_frames_decoded=idx + 1)
    return kept, info
