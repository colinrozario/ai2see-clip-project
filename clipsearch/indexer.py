"""`index` command: sample every video once, embed multi-view crops, save to disk.

Index layout (directory):
  manifest.json    model/weights/device/sampling/view config, per-video info, timings, versions
  embeddings.npy   float16 [n_frames, n_views, dim], L2-normalized per view
  frames.json      [{"video_id", "frame_idx", "time_s"}] aligned with embeddings rows
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .device import describe_device, pick_device
from .model import DEFAULT_MODEL, DEFAULT_PRETRAINED, Encoder
from .video import VideoInfo, iter_sampled_frames, list_videos, probe_size
from .views import min_view_px, view_boxes

DEFAULT_FPS = 2.0
DEFAULT_VIEWS = "s2"
BATCH_VIEWS = 64


def build_index(videos_dir, out_dir, device="auto", model_name=DEFAULT_MODEL, pretrained=DEFAULT_PRETRAINED,
                fps=DEFAULT_FPS, view_set=DEFAULT_VIEWS, log=print) -> dict:
    t_start = time.perf_counter()
    device = pick_device(device)
    videos = list_videos(videos_dir)
    enc = Encoder(model_name, pretrained, device)
    log(f"[index] {len(videos)} videos | model {model_name}/{pretrained} | device {describe_device(device)} | "
        f"{fps} fps | views {view_set}")

    all_emb: list[np.ndarray] = []
    frames_meta: list[dict] = []
    video_meta: list[dict] = []
    t_embed = 0.0
    view_names = None

    for vid, path in videos:
        t_v = time.perf_counter()
        info = VideoInfo()
        # Decode straight to the smallest resolution at which the smallest view still has at least
        # the encoder's input size (e.g. 1080p -> 960x540 for 256 px tiles of half height).
        w0, h0 = probe_size(path)
        scale = min(1.0, enc.image_size / min_view_px(w0, h0, view_set))
        out_size = None if scale >= 0.999 else (max(2, round(w0 * scale / 2) * 2), max(2, round(h0 * scale / 2) * 2))
        pending: list[torch.Tensor] = []
        n_pending_frames = 0
        vid_emb: list[np.ndarray] = []
        boxes = None

        def flush():
            nonlocal pending, n_pending_frames, t_embed
            if not pending:
                return
            t0 = time.perf_counter()
            batch = torch.cat(pending)
            feats = enc.encode_views(batch)
            t_embed += time.perf_counter() - t0
            vid_emb.append(feats.reshape(n_pending_frames, len(boxes), -1))
            pending, n_pending_frames = [], 0

        for fr in iter_sampled_frames(path, fps, info, out_size):
            if boxes is None:
                h, w = fr.rgb.shape[:2]
                boxes = view_boxes(w, h, view_set)
                if view_names is None:
                    view_names = [n for n, _ in boxes]
                elif len(boxes) != len(view_names):
                    raise ValueError(f"{vid}: view layout differs from other videos ({len(boxes)} vs {len(view_names)})")
            pending.append(enc.frame_to_views(fr.rgb, boxes))
            n_pending_frames += 1
            frames_meta.append({"video_id": vid, "frame_idx": fr.frame_idx, "time_s": fr.time_s})
            if n_pending_frames * len(boxes) >= BATCH_VIEWS:
                flush()
        flush()
        if not vid_emb:
            log(f"[index] WARNING: {vid}: no frames decoded, skipped")
            continue
        all_emb.append(np.concatenate(vid_emb))
        video_meta.append({"video_id": vid, "file": path.name, "width": w0, "height": h0,
                           "decoded_as": [info.width, info.height],
                           "fps": info.fps, "duration_s": info.duration_s,
                           "frames_decoded": info.n_frames_decoded, "frames_sampled": info.n_frames_sampled,
                           "seconds": round(time.perf_counter() - t_v, 3)})
        log(f"[index] {vid}: {info.n_frames_sampled}/{info.n_frames_decoded} frames, "
            f"{info.duration_s:.1f}s video, {time.perf_counter() - t_v:.1f}s")

    emb = np.concatenate(all_emb).astype(np.float16)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    (out / "frames.json").write_text(json.dumps(frames_meta), encoding="utf-8")

    total_s = time.perf_counter() - t_start
    manifest = {
        "format": 1,
        "clipsearch_version": __version__,
        "model": {"name": model_name, "pretrained": pretrained, "image_size": enc.image_size,
                  "logit_scale": enc.logit_scale, "logit_bias": enc.logit_bias},
        "sampling": {"strategy": "uniform_pts_grid", "fps": fps},
        "views": {"set": view_set, "names": view_names},
        "device": describe_device(device),
        "videos": video_meta,
        "n_frames": int(emb.shape[0]),
        "n_views_embedded": int(emb.shape[0] * emb.shape[1]),
        "embedding_shape": list(emb.shape),
        "timing_s": {"total": round(total_s, 3), "model_load": round(enc.load_s, 3), "embed": round(t_embed, 3)},
        "env": {"python": sys.version.split()[0], "torch": torch.__version__,
                "open_clip": __import__("open_clip").__version__, "platform": platform.platform()},
        "created_unix": int(time.time()),
    }
    size = sum(p.stat().st_size for p in out.iterdir() if p.is_file()) + len(json.dumps(manifest))
    manifest["index_bytes"] = size
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[index] wrote {out} | {emb.shape[0]} frames x {emb.shape[1]} views x {emb.shape[2]} dims | "
        f"{size / 1e6:.2f} MB | total {total_s:.1f}s (model load {enc.load_s:.1f}s, embed {t_embed:.1f}s)")
    return manifest


def run_index(args) -> int:
    build_index(args.videos, args.out, device=args.device,
                model_name=getattr(args, "model", DEFAULT_MODEL) or DEFAULT_MODEL,
                pretrained=getattr(args, "pretrained", DEFAULT_PRETRAINED) or DEFAULT_PRETRAINED,
                fps=getattr(args, "fps", DEFAULT_FPS) or DEFAULT_FPS,
                view_set=getattr(args, "views", DEFAULT_VIEWS) or DEFAULT_VIEWS)
    return 0
