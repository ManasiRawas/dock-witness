import hashlib
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from witness.case import Order, Photo, judge, letter, open_photo, pack, tower_link
from witness.eye import Eye, Look, quality
from witness.labels import Label, Reading, cover, from_text, read

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "data" / "deliveries.json").read_text())


@pytest.fixture(scope="module")
def eye():
    return Eye()


@pytest.fixture(scope="module")
def seen(eye):
    return {po: [open_photo(f, (ROOT / "data" / "photos" / f).read_bytes(), eye) for f in s["photos"]] for po, s in D.items()}


def order(po="PO-7741"):
    s = D[po]
    return Order(po, s["supplier"], s["part"], s["plant"], s["boxes"], s["units_per_box"], s["unit_price"])


def fake(box, verdict="intact", po="PO-7741", part="battery", units=24, tag=""):
    data = f"{box}{verdict}{po}{tag}".encode()
    return Photo(f"{box}{tag}.jpg", data, np.zeros((4, 4, 3), "uint8"), Look(verdict, ["reason"]), Reading(Label(po, part, units, box, 8)), hashlib.sha256(data).hexdigest())


def test_damaged_delivery(seen):
    c = judge(order(), seen["PO-7741"], 6)
    assert c.missing == [4, 8] and c.damaged == [2, 5, 7] and c.ready
    assert c.lost_units == 120 and c.claim == 37_200 and c.good_units == 72


def test_clean_delivery_claims_nothing(seen):
    c = judge(order("PO-7802"), seen["PO-7802"], 3)
    assert c.ready and c.lost_units == 0 and c.claim == 0


def test_tricky_delivery_is_not_ready(seen):
    c = judge(order("PO-7815"), seen["PO-7815"], 5)
    t = " ".join(f.text for f in c.findings)
    assert not c.ready
    for words in ("not sure", "photographed more than once", "blurred", "belongs to PO-7650", "photos prove 2"):
        assert words in t


def test_no_claim_without_an_agreeing_human_count():
    p = [fake(b) for b in range(1, 7)]
    assert judge(order(), p, 6).ready
    assert not judge(order(), p, 7).ready and not judge(order(), p, 5).ready and not judge(order(), p, None).ready and not judge(order(), [], 0).ready


def test_same_box_twice_counts_once_and_keeps_the_worst_side():
    c = judge(order(), [fake(1), fake(1, "damaged"), fake(1, tag="b")], 1)
    assert c.received == 1 and c.damaged == [1]
    assert judge(order(), [fake(1), fake(1)], 1).received == 1


def test_wrong_labels_never_count():
    for p in (fake(9), fake(1, part="motor"), fake(1, units=99), fake(1, po="PO-0001")):
        c = judge(order(), [p], 0)
        assert c.received == 0 and not c.ready


def test_a_person_can_settle_an_unsure_box():
    p = fake(1, "unsure")
    assert not judge(order(), [p], 1).ready
    p.person = "damaged"
    c = judge(order(), [p], 1)
    assert c.ready and c.damaged == [1]


def test_bad_photos_are_refused(eye):
    good = cv2.cvtColor(cv2.imread(str(ROOT / "data/photos/PO-7741_1.jpg")), cv2.COLOR_BGR2RGB)
    assert eye.look(good).verdict == "intact"
    assert eye.look((good * .12).astype("uint8")).verdict == "retake"
    assert eye.look(cv2.GaussianBlur(good, (0, 0), 14)).verdict == "retake"
    assert eye.look(good[:200, :200]).verdict == "retake"
    rng = np.random.default_rng(0)
    assert eye.look(rng.integers(0, 255, (600, 600, 3), "uint8")).verdict == "retake"
    page = np.full((700, 900, 3), 245, "uint8")
    for y in range(40, 680, 26):
        cv2.putText(page, "This is a page of text, not a parcel", (30, y), cv2.FONT_HERSHEY_SIMPLEX, .8, (20, 20, 20), 2)
    assert eye.look(page).verdict == "retake"
    assert not quality(good)[0]
    with pytest.raises(ValueError):
        open_photo("x.jpg", b"not a photo", eye)


def test_label_is_read_from_code_or_print():
    img = cv2.cvtColor(cv2.imread(str(ROOT / "data/photos/PO-7741_2.jpg")), cv2.COLOR_BGR2RGB)
    r = read(img)
    assert r.label == Label("PO-7741", "battery", 24, 2, 8, "QR code") and r.quad.shape == (4, 2)
    torn = img.copy()
    x = r.quad
    mid = (x[0] + x[2]) / 2
    cv2.fillConvexPoly(torn, np.array([(x[0] + x[1]) / 2 + 4, x[1], (x[1] * .25 + x[2] * .75), (mid * .5 + (x[2] + x[3]) / 4)], "int32"), (120, 90, 60))
    r2 = read(torn)
    assert r2.label and (r2.label.po, r2.label.part, r2.label.units, r2.label.box, r2.label.boxes, r2.label.how) == ("PO-7741", "battery", 24, 2, 8, "printed text")
    assert np.abs(cover(img, r.quad).astype(int) - img).max() > 60


def test_text_label_needs_every_fact():
    assert from_text(["PO-7741", "BATTERY", "24 UNITS", "BOX 3 OF 8"]).box == 3
    assert from_text(["PO-7741", "BATTERY", "BOX 3 OF 8"]) is None and from_text([]) is None


def test_evidence_pack_proves_the_originals(seen):
    ph = seen["PO-7741"]
    z = zipfile.ZipFile(io.BytesIO(pack(judge(order(), ph, 6), ph)))
    e = json.loads(z.read("evidence.json"))
    assert len(e["photos"]) == 6 and e["claim_eur"] == 37_200
    for r in e["photos"]:
        assert hashlib.sha256(z.read(r["file"])).hexdigest() == r["sha256"]
        assert r["marked"] in z.namelist()
    assert "120 of 192 units" in z.read("claim.html").decode()


def test_letter_and_link():
    c = judge(order(), [fake(b) for b in range(1, 8)], 7)
    assert "1 of 8 boxes did not arrive (box 8)" in letter(c) and "EUR 7,440" in letter(c)
    assert tower_link(c, "https://x").startswith("https://x/?receipt=ey")


def test_published_accuracy_matches_the_saved_scores():
    import pandas as pd
    r, h = json.loads((ROOT / "model/report.json").read_text()), pd.read_csv(ROOT / "model/held_out.csv")
    assert len(h) == r["photos"] == 300 and (~h.sure).sum() == r["sent_to_person"]
    assert h[h.sure].right.mean() == pytest.approx(r["sure_accuracy"])
    assert (h.sure & ~h.right & (h.label == "damaged")).sum() == r["missed_damage"]
