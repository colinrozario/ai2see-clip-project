"""Vision-language encoder wrapper (OpenCLIP: CLIP, SigLIP/SigLIP2, PE-Core ...).

Image preprocessing is done on the device with torch (crop -> square resize -> normalize)
instead of PIL per view: with ~11 views per frame, CPU-side PIL resizing would dominate
indexing time.
"""

from __future__ import annotations

import time

import numpy as np
import open_clip
import torch
import torch.nn.functional as F

DEFAULT_MODEL = "ViT-B-16-SigLIP2-256"
DEFAULT_PRETRAINED = "webli"

# Generic prompt templates (prompt ensembling, Radford et al. 2021). Not query-specific.
TEMPLATES = [
    "{}",
    "a photo of {}",
    "a surveillance camera image of {}",
    "a CCTV frame showing {}",
]


class Encoder:
    def __init__(self, model_name: str, pretrained: str, device: str):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        t0 = time.perf_counter()
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
        self.model = model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        cfg = open_clip.get_model_preprocess_cfg(model)
        size = cfg.get("size", 224)
        self.image_size = size if isinstance(size, int) else size[0]
        self.mean = torch.tensor(cfg.get("mean", (0.48145466, 0.4578275, 0.40821073)), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.get("std", (0.26862954, 0.26130258, 0.27577711)), device=device).view(1, 3, 1, 1)
        self.use_amp = device.startswith("cuda")
        self.load_s = time.perf_counter() - t0
        # SigLIP-family models expose a learned bias; their score is a calibrated sigmoid
        self.logit_scale = float(model.logit_scale.exp().item()) if hasattr(model, "logit_scale") else 100.0
        lb = getattr(model, "logit_bias", None)
        self.logit_bias = float(lb.item()) if lb is not None else None

    # ---------- images ----------
    def frame_to_views(self, rgb: np.ndarray, boxes) -> torch.Tensor:
        """HxWx3 uint8 frame -> (V, 3, S, S) normalized tensor on device."""
        x = torch.from_numpy(rgb).to(self.device, non_blocking=True).permute(2, 0, 1).float().div_(255.0)
        _, h, w = x.shape
        S = self.image_size
        out = []
        for _, box in boxes:
            if box is None:  # letterbox full frame to a square, pad with black
                s = max(h, w)
                canvas = torch.zeros(3, s, s, device=self.device)
                y0, x0 = (s - h) // 2, (s - w) // 2
                canvas[:, y0:y0 + h, x0:x0 + w] = x
                crop = canvas
            else:
                x0, y0, x1, y1 = box
                crop = x[:, y0:y1, x0:x1]
            out.append(F.interpolate(crop.unsqueeze(0), size=(S, S), mode="bicubic", antialias=True, align_corners=False))
        v = torch.cat(out).clamp_(0, 1)
        return (v - self.mean) / self.std

    @torch.inference_mode()
    def encode_views(self, batch: torch.Tensor) -> np.ndarray:
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            f = self.model.encode_image(batch)
        f = F.normalize(f.float(), dim=-1)
        return f.cpu().numpy()

    # ---------- text ----------
    @torch.inference_mode()
    def encode_texts(self, texts: list[str]) -> np.ndarray:
        tok = self.tokenizer(texts).to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
            f = self.model.encode_text(tok)
        return F.normalize(f.float(), dim=-1).cpu().numpy()

    def encode_query(self, text: str, templates=TEMPLATES) -> np.ndarray:
        """Prompt-ensembled query embedding (mean of normalized template embeddings)."""
        e = self.encode_texts([t.format(text) for t in templates]).mean(0)
        return e / np.linalg.norm(e)

    def encode_queries(self, texts: list[str], templates=TEMPLATES) -> np.ndarray:
        """encode_query for several texts in ONE text-encoder call (cp4, NOTES C4.4).

        A call costs about the same for 4 or 16 prompts on a small GPU (launch-bound), so a
        request's main text, rejection phrase and event references are encoded together.
        """
        k = len(templates)
        e = self.encode_texts([t.format(x) for x in texts for t in templates]).reshape(len(texts), k, -1).mean(1)
        return e / np.linalg.norm(e, axis=1, keepdims=True)
