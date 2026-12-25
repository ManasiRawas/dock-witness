"""
The case: what was ordered, what the photos prove, and what to claim.

Boxes are counted by their labels, not by looking at a pile, so photographing one box twice does not
turn it into two. A person's own count is the second witness. If the two disagree, no claim is final.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

from .eye import Eye, Look, mark
from .labels import Reading, cover, read


@dataclass(frozen=True)
class Order:
    po: str
    supplier: str
    part: str
    plant: str
    boxes: int
    units_per_box: int
    unit_price: float

    @property
    def units(self) -> int:
        return self.boxes * self.units_per_box


@dataclass
class Photo:
    name: str
    data: bytes
    rgb: np.ndarray = field(repr=False)
    look: Look
    reading: Reading
    sha: str
    person: str | None = None              # a person's decision overrides the model: damaged or intact

    @property
    def verdict(self) -> str:
        return self.person or self.look.verdict


def open_photo(name: str, data: bytes, eye: Eye, with_text: bool = True) -> Photo:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)          # also applies the phone's rotation
    if img is None:
        raise ValueError(f"{name} is not a photo I can open.")
    k = 1600 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    reading = read(rgb, with_text)
    return Photo(name, data, rgb, eye.look(cover(rgb, reading.quad), rgb), reading, hashlib.sha256(data).hexdigest())


@dataclass
class Finding:
    kind: str            # stop (needs a person), fact
    text: str


@dataclass
class Case:
    order: Order
    boxes: dict[int, str]                 # box number -> damaged, intact, unsure
    missing: list[int]
    findings: list[Finding]
    ready: bool

    @property
    def received(self) -> int:
        return len(self.boxes)

    @property
    def damaged(self) -> list[int]:
        return sorted(b for b, v in self.boxes.items() if v == "damaged")

    @property
    def good_units(self) -> int:
        return sum(v == "intact" for v in self.boxes.values()) * self.order.units_per_box

    @property
    def lost_units(self) -> int:
        return (len(self.missing) + len(self.damaged)) * self.order.units_per_box

    @property
    def claim(self) -> float:
        return self.lost_units * self.order.unit_price


def judge(order: Order, photos: list[Photo], counted: int | None) -> Case:
    out: list[Finding] = []
    boxes: dict[int, str] = {}
    rank = {"intact": 0, "retake": 1, "unsure": 2, "damaged": 3}
    seen_sha: dict[str, str] = {}
    for p in photos:
        if p.sha in seen_sha:
            out.append(Finding("fact", f"{p.name} is the same file as {seen_sha[p.sha]}. Counted once."))
            continue
        seen_sha[p.sha] = p.name
        lab = p.reading.label
        if lab is None and p.verdict == "retake":
            out.append(Finding("stop", f"{p.name}: {p.look.reasons[0]}"))
            continue
        if lab is None:
            out.append(Finding("stop", f"{p.name}: no readable label, so I cannot say which box this is."))
            continue
        if lab.po != order.po:
            out.append(Finding("stop", f"{p.name}: this box belongs to {lab.po}, not {order.po}. Set it aside."))
            continue
        if not 1 <= lab.box <= order.boxes or lab.part != order.part or lab.units != order.units_per_box:
            out.append(Finding("stop", f"{p.name}: the label says {lab.units} x {lab.part}, box {lab.box}. That does not match the order."))
            continue
        if lab.box in boxes:
            out.append(Finding("fact", f"Box {lab.box} was photographed more than once. Counted once, worst side kept."))
        v = p.verdict
        boxes[lab.box] = v if lab.box not in boxes or rank[v] > rank[boxes[lab.box]] else boxes[lab.box]
        if p.verdict == "retake":
            out.append(Finding("stop", f"Box {lab.box}: {p.look.reasons[0]}"))
        elif p.verdict == "unsure":
            out.append(Finding("stop", f"Box {lab.box}: the model is not sure. A person has to decide."))
    missing = [b for b in range(1, order.boxes + 1) if b not in boxes]
    if counted is None:
        out.append(Finding("stop", "Count the boxes on the dock yourself. I need a second witness."))
    elif counted != len(boxes):
        out.append(Finding("stop", f"You counted {counted} boxes, but the photos prove {len(boxes)}. " + ("Photograph the others." if counted > len(boxes) else "Count again.")))
    elif photos:
        out.append(Finding("fact", f"Your count and the photos agree: {counted} boxes."))
    ready = bool(photos) and not any(f.kind == "stop" for f in out)
    return Case(order, dict(sorted(boxes.items())), missing, out, ready)


def tower_link(case: Case, base: str) -> str:
    raw = json.dumps({"part": case.order.part, "ordered": case.order.units, "good": case.good_units, "ref": case.order.po}).encode()
    return f"{base}/?receipt={base64.urlsafe_b64encode(raw).decode().rstrip('=')}"


def nums(xs) -> str:
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def letter(case: Case) -> str:
    o, bits = case.order, []
    if case.missing:
        bits.append(f"{len(case.missing)} of {o.boxes} boxes did not arrive (box {nums(case.missing)}).")
    if case.damaged:
        bits.append(f"{len(case.damaged)} {'boxes' if len(case.damaged) > 1 else 'box'} arrived damaged (box {nums(case.damaged)}).")
    return (f"Subject: Claim for order {o.po}, {case.lost_units} units short or damaged\n\nDear {o.supplier} team,\n\n"
            f"We received order {o.po} at our {o.plant} plant. " + " ".join(bits) + "\n\n"
            f"That is {case.lost_units} of {o.units} units, worth EUR {case.claim:,.0f}. Photos of every box received are attached, each with a fingerprint that shows if it was changed.\n\n"
            "Could you please confirm a replacement date or a credit note? If the damage happened in transport, tell us which carrier report you need and we will send it the same day.\n\nThank you,\nReceiving team, Velora")


def pack(case: Case, photos: list[Photo], when: datetime | None = None) -> bytes:
    """Evidence pack: claim, originals exactly as taken, marked copies and a list of fingerprints."""
    when = when or datetime.now(timezone.utc)
    rows, files = [], []
    for i, p in enumerate(photos, 1):
        lab = p.reading.label
        ext = p.name.rsplit(".", 1)[-1].lower() if "." in p.name else "jpg"
        base = f"{i:02d}"
        _, m = cv2.imencode(".jpg", cv2.cvtColor(mark(p.rgb, p.look), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        files += [(f"originals/{base}.{ext}", p.data), (f"marked/{base}.jpg", m.tobytes())]
        rows.append({"file": f"originals/{base}.{ext}", "sha256": p.sha, "box": lab.box if lab else None, "order": lab.po if lab else None, "label_read_from": lab.how if lab else None,
                     "model_score": round(p.look.score, 3), "model_verdict": p.look.verdict, "person_verdict": p.person, "marked": f"marked/{base}.jpg"})
    body = {"order": case.order.__dict__, "created_utc": when.isoformat(timespec="seconds"), "missing_boxes": case.missing, "damaged_boxes": case.damaged, "claim_eur": case.claim, "photos": rows}
    e = html.escape
    cards = "".join(f"<figure><img src='{r['marked']}'><figcaption><b>Box {e(str(r['box']))}</b>, {e(r['person_verdict'] or r['model_verdict'])}{' (decided by a person)' if r['person_verdict'] else ''}<br><code>{r['sha256'][:32]}</code></figcaption></figure>" for r in rows)
    page = (f"<!doctype html><html lang=en><meta charset=utf-8><title>Claim {e(case.order.po)}</title><style>body{{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 20px;color:#1b1713}}pre{{white-space:pre-wrap;font:inherit}}"
            f"section{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:16px}}figure{{margin:0;break-inside:avoid}}img{{width:100%}}code{{font-size:12px;color:#665}}</style><h1>Claim for order {e(case.order.po)}</h1>"
            f"<p>Created {when:%d %B %Y, %H:%M} UTC with Dock Witness.</p><pre>{e(letter(case))}</pre><h2>Evidence</h2><section>{cards}</section>"
            "<p>The codes are the first half of each original photo's SHA-256 fingerprint. The full list is in evidence.json. Changing one pixel changes the fingerprint.</p></html>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("claim.html", page)
        z.writestr("evidence.json", json.dumps(body, indent=1))
        for n, d in files:
            z.writestr(n, d)
    return buf.getvalue()
