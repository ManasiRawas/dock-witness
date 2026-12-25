"""
The eye: is this photo good enough, is there a parcel in it, is the parcel damaged, and where?

It has three answers: damaged, intact, or "I am not sure". The thresholds were set on photos the model
had not seen, so it only commits where it was reliable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).resolve().parents[1] / "model"
SIZE = 512
BLUR, DARK, BRIGHT = 45.0, 45.0, 225.0


@dataclass
class Look:
    verdict: str                     # damaged, intact, unsure, retake
    reasons: list[str]
    score: float = 0.0
    chance: float = 0.0
    heat: np.ndarray | None = field(default=None, repr=False)
    sharpness: float = 0.0
    distance: float = 0.0


def quality(rgb: np.ndarray) -> tuple[list[str], float]:
    """Reasons to ask for another photo, checked before the model is allowed to speak."""
    h, w = rgb.shape[:2]
    out = []
    if min(h, w) < 300:
        out.append(f"The photo is only {w} x {h} pixels. I need at least 300 on the short side.")
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = 640 / max(h, w)
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    light = float(g.mean())
    if light < DARK:
        out.append("The photo is too dark.")
    elif light > BRIGHT and sharp < 4 * BLUR:
        out.append("The photo is overexposed.")
    if sharp < BLUR and light >= DARK:
        out.append("The photo is blurred. Hold still or move closer.")
    return out, sharp


class Eye:
    def __init__(self, folder: Path = MODEL):
        self.folder = folder
        h = np.load(folder / "head.npz")
        self.w, self.b, self.lo, self.hi, self.far = h["w"], float(h["b"]), float(h["lo"]), float(h["hi"]), float(h["far"])
        self.bank = h["bank"].astype("float32")

    @cached_property
    def net(self) -> ort.InferenceSession:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 2
        return ort.InferenceSession(str(self.folder / "eye.onnx"), o, providers=["CPUExecutionProvider"])

    def grid(self, rgb: np.ndarray) -> np.ndarray:
        x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA if min(rgb.shape[:2]) > SIZE else cv2.INTER_CUBIC)
        return self.net.run(None, {"photo": x.astype("float32").transpose(2, 0, 1)[None] / 255})[0][0]

    def look(self, rgb: np.ndarray, original: np.ndarray | None = None) -> Look:
        """rgb is what the model judges (label covered); quality is measured on the original photo."""
        bad, sharp = quality(rgb if original is None else original)
        if bad:
            return Look("retake", bad, sharpness=sharp)
        g = self.grid(rgb)
        f = g.mean((1, 2))
        u = f / np.linalg.norm(f)
        distance = float(1 - np.sort(self.bank @ u)[-5:].mean())
        score = float(f @ self.w + self.b)
        chance = float(1 / (1 + np.exp(-score)))
        if distance > self.far:
            return Look("retake", ["I do not recognise a parcel in this photo. Fill the frame with one box."], score, chance, None, sharp, distance)
        heat = np.einsum("chw,c->hw", g, self.w)                 # the same layer, cell by cell: which cells push towards "damaged"
        heat = np.clip(heat, 0, None)
        heat = cv2.resize(heat.astype("float32"), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        heat = np.clip(heat / max(float(heat.max()), 1e-6), 0, 1)
        if score >= self.hi:
            return Look("damaged", ["Damage is visible in the marked area."], score, chance, heat, sharp, distance)
        if score <= self.lo:
            return Look("intact", ["No damage visible on the side in the photo."], score, chance, heat, sharp, distance)
        return Look("unsure", ["I see something, but not clearly enough to decide. Please look at this box yourself."], score, chance, heat, sharp, distance)


def mark(rgb: np.ndarray, look: Look) -> np.ndarray:
    """Outline the area that made the model say damaged. Used only when it saw something."""
    if look.heat is None or look.verdict not in ("damaged", "unsure"):
        return rgb
    out = rgb.copy()
    mask = (look.heat > 0.5).astype("uint8")
    lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = [c for c in lines if cv2.contourArea(c) > 0.004 * mask.size]
    t = max(3, round(min(rgb.shape[:2]) / 130))
    cv2.drawContours(out, keep, -1, (255, 255, 255), t * 2)
    cv2.drawContours(out, keep, -1, (214, 40, 40), t)
    return out
