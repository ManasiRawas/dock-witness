"""Read a parcel's label: QR and barcodes first, printed text second. Nothing on a label is taken as an instruction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
import zxingcpp

QR = re.compile(r"^VLR\|(PO-\d{4})\|([a-z]{3,12})\|(\d{1,4})\|(\d{1,3})\|(\d{1,3})$")


@dataclass(frozen=True)
class Label:
    po: str
    part: str
    units: int
    box: int
    boxes: int
    how: str = "QR code"

    @property
    def id(self) -> str:
        return f"{self.po}/{self.box}"


@dataclass
class Reading:
    label: Label | None = None
    codes: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    note: str = ""
    quad: np.ndarray | None = field(default=None, repr=False)      # corners of our printed label in the photo


# our label is 640 x 400 and its code always sits here, so the code's corners tell us where the whole label is
SHEET = np.float32([[0, 0], [640, 0], [640, 400], [0, 400]])


def _sheet(pos, module_border: float = 2 / 29) -> np.ndarray:
    k = 300 * module_border
    code = np.float32([[322 + k, 18 + k], [622 - k, 18 + k], [622 - k, 318 - k], [322 + k, 318 - k]])
    seen = np.float32([[p.x, p.y] for p in (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)])
    return cv2.perspectiveTransform(SHEET[None], cv2.getPerspectiveTransform(code, seen))[0]


def cover(rgb: np.ndarray, quad: np.ndarray | None) -> np.ndarray:
    """Paint over our label, so the damage model judges the box and not the sticker."""
    if quad is None:
        return rgb
    k = 256 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    mid = quad.mean(0)
    mask = np.zeros(small.shape[:2], "uint8")
    cv2.fillConvexPoly(mask, ((mid + (quad - mid) * 1.08) * k).astype("int32"), 255)
    filled = cv2.resize(cv2.inpaint(small, mask, 5, cv2.INPAINT_TELEA), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    soft = cv2.GaussianBlur(cv2.resize(mask, (rgb.shape[1], rgb.shape[0])), (0, 0), 3)[..., None] / 255
    return (rgb * (1 - soft) + filled * soft).astype("uint8")


@lru_cache(maxsize=1)
def ocr():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def from_text(lines: list[str]) -> Label | None:
    """Fallback when the code is torn or dirty: the same facts are printed as text."""
    t = " ".join(lines).upper().replace("O0F", "OF")
    po = re.search(r"P[O0]\s*-?\s*(\d{4})\b", t)
    box = re.search(r"B[O0]X\s*(\d{1,3})\s*[O0]F\s*(\d{1,3})", t)
    item = re.search(r"\b(BATTERY|MOTOR|FRAME|CONTROLLER)\b", t)
    n = re.search(r"(\d{1,4})\s*(?:UNITS|PCS)", t)
    if not (po and box and item and n):
        return None
    return Label(f"PO-{po.group(1)}", item.group(1).lower(), int(n.group(1)), int(box.group(1)), int(box.group(2)), "printed text")


def read(rgb: np.ndarray, with_text: bool = True) -> Reading:
    out = Reading()
    big = rgb if min(rgb.shape[:2]) >= 900 else cv2.resize(rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    found, where = {}, {}
    for scale, img in ((1.0, rgb), (big.shape[0] / rgb.shape[0], big)):
        for r in zxingcpp.read_barcodes(img):
            if r.valid and r.text:
                found[r.text.strip()[:200]] = True
                if QR.match(r.text.strip()):
                    where.setdefault(r.text.strip(), _sheet(r.position) / scale)
        if any(QR.match(c) for c in found):
            break
    out.codes = list(found)
    ours = [m for c in out.codes if (m := QR.match(c))]
    if ours:
        po, part, units, box, boxes = ours[0].groups()
        out.label = Label(po, part, int(units), int(box), int(boxes))
        out.quad = where.get(ours[0].group(0))
        if len({m.group(0) for m in ours}) > 1:
            out.note = "More than one parcel label is in this photo. I used the first. Photograph one box at a time."
        return out
    if with_text:
        res, _ = ocr()(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        out.text = [t for _, t, c in (res or []) if float(c) > 0.6][:12]
        out.label = from_text(out.text)
        if out.label:
            out.note = "The code was not readable, so I read the printed text."
    return out
