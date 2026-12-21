"""Video discovery and timestamp-preserving frame sampling (PyAV / FFmpeg).

Timestamps are taken from each decoded frame's presentation timestamp (PTS),
relative to the video stream's start time, so `time_s` is seconds from the start
of the supplied MP4 even for variable-frame-rate files or a non-zero start PTS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    width: int = 0
    height: int = 0
    fps: float = 0.0
    duration_s: float = 0.0
    n_frames_decoded: int = 0
    n_frames_sampled: int = 0
    extra: dict = field(default_factory=dict)


def probe_size(path: str | Path) -> tuple[int, int]:
    """(width, height) of the first video stream, without decoding."""
    with av.open(str(path)) as c:
        cc = c.streams.video[0].codec_context
        return cc.width, cc.height


def iter_sampled_frames(path: str | Path, fps: float, info: VideoInfo,
                        out_size: tuple[int, int] | None = None) -> Iterator[SampledFrame]:
    """Decode the video once, yielding the first frame at or after each target time on a
    uniform grid of `fps` samples per second (0, 1/fps, 2/fps, ...). Streaming keeps memory
    flat regardless of video length. `info` is filled in as decoding proceeds.

    Every frame is decoded (H.264 inter-frames need their references anyway); only kept
    frames are converted to RGB, which is the expensive step. If `out_size` (w, h) is given the
    conversion also downscales (FFmpeg swscale), so no pixels are moved that the encoder would
    throw away anyway.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        tb = float(stream.time_base) if stream.time_base else None
        start_pts = stream.start_time or 0
        rate = float(stream.average_rate) if stream.average_rate else 30.0

        step = 1.0 / fps
        next_t = 0.0
        idx = -1
        last_t = 0.0
        for frame in container.decode(stream):
            idx += 1
            if frame.pts is not None and tb is not None:
                t = (frame.pts - start_pts) * tb
            else:
                t = idx / rate
            last_t = t
            if t + 1e-6 >= next_t:  # tolerance: keep a frame sitting exactly on k/fps
                if out_size is not None:
                    rgb = frame.to_ndarray(format="rgb24", width=out_size[0], height=out_size[1],
                                           interpolation="AREA")
                else:
                    rgb = frame.to_ndarray(format="rgb24")
                info.height, info.width = rgb.shape[:2]
                info.n_frames_sampled += 1
                yield SampledFrame(round(float(t), 3), idx, rgb)
                while next_t <= t + 1e-6:  # next grid point after t
                    next_t += step
        info.fps = rate
        info.n_frames_decoded = idx + 1
        info.duration_s = round(float(last_t) + 1.0 / rate, 3)
