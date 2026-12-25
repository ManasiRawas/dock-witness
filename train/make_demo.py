"""
Build the demo deliveries: put printed Velora labels on public CC BY 4.0 box photos.
The parcels used here are kept out of the final model's training (see demo_groups.txt).

    python train/make_demo.py PHOTO_DIR
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import qrcode
from PIL import Image, ImageDraw, ImageFont

SRC, OUT = Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "data"
m = pd.read_csv(SRC / "manifest.csv")
font = lambda s, b=True: ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if b else ''}.ttf", s)
# photo, box number, centre of the label (share of width, height), width of the label, extra
SETS = {
    "PO-7741": {"supplier": "Ningde Cells", "part": "battery", "plant": "Wroclaw", "boxes": 8, "units_per_box": 24, "unit_price": 310, "counted": 6,
                "title": "Crushed and short", "story": "Eight boxes of batteries ordered. Six are on the dock and some look bad.",
                "photos": [("intact_066_nb", 1, .5, .42, .36), ("dent_006_nb", 2, .5, .5, .36), ("intact_067_nb", 3, .5, .55, .36), ("crushed_corner_008_nb", 5, .5, .62, .36), ("intact_079_nb", 6, .45, .55, .26), ("tear_010_nb", 7, .3, .7, .3)]},
    "PO-7802": {"supplier": "Stuttgart Drives", "part": "motor", "plant": "Pune", "boxes": 3, "units_per_box": 12, "unit_price": 180, "counted": 3,
                "title": "A clean delivery", "story": "Three boxes of motors ordered, three delivered. Nothing to claim, and it should say so.",
                "photos": [("intact_075_nb", 1, .5, .55, .26), ("intact_090_nb", 2, .52, .45, .24), ("intact_040_nb", 3, .5, .5, .26)]},
    "PO-7815": {"supplier": "Penang Boards", "part": "controller", "plant": "Pune", "boxes": 5, "units_per_box": 40, "unit_price": 65, "counted": 5,
                "title": "The tricky one", "story": "A stain, a blurred photo, one box photographed twice and one box from another order. It should not claim anything yet.",
                "photos": [("val/damaged/wet_stain_010_nb", 1, .33, .62, .28), ("intact_076_nb", 2, .5, .5, .26), ("intact_076_nb", 2, .5, .5, .26, "crop"), ("intact_069_nb", 3, .5, .55, .36, "blur"), ("intact_056_nb", 4, .5, .5, .24, "other")]},
}


def label(po, part, units, box, boxes, supplier):
    im = Image.new("RGB", (640, 400), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([4, 4, 635, 395], outline="black", width=5)
    q = qrcode.QRCode(border=2, box_size=10, error_correction=qrcode.constants.ERROR_CORRECT_M)
    q.add_data(f"VLR|{po}|{part}|{units}|{box}|{boxes}")
    im.paste(q.make_image().convert("RGB").resize((300, 300), Image.NEAREST), (322, 18))
    d.text((26, 24), "VELORA", font=font(50), fill="black")
    d.text((26, 88), supplier, font=font(26, False), fill="black")
    d.text((26, 138), po, font=font(48), fill="black")
    d.text((26, 206), part.upper(), font=font(38), fill="black")
    d.text((26, 256), f"{units} UNITS", font=font(38), fill="black")
    d.rectangle([4, 322, 635, 395], fill="black")
    d.text((26, 334), f"BOX {box} OF {boxes}", font=font(44), fill="white")
    return np.asarray(im)


used, credits = set(), {}
for po, s in SETS.items():
    files = []
    for k, (name, box, cx, cy, wd, *extra) in enumerate(s["photos"], 1):
        extra = extra[0] if extra else ""
        row = m[m.file.str.endswith(name + ".jpg")].iloc[0]
        used.add(row.group_id)
        img = np.asarray(Image.open(SRC / row.file).convert("RGB").resize((1280, 1280), Image.LANCZOS)).copy()
        lab = label("PO-7650" if extra == "other" else po, s["part"], s["units_per_box"], box, s["boxes"], s["supplier"])
        w, h = int(wd * 1280), int(wd * 1280 * 400 / 640)
        rng = np.random.default_rng(k * 7 + box)
        a = np.float32([[0, 0], [640, 0], [640, 400], [0, 400]])
        x0, y0 = cx * 1280 - w / 2, cy * 1280 - h / 2
        b = np.float32([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]]) + rng.uniform(-.025, .025, (4, 2)).astype("float32") * w
        M = cv2.getPerspectiveTransform(a, b)
        warped = cv2.warpPerspective(lab, M, (1280, 1280), flags=cv2.INTER_AREA)
        mask = cv2.GaussianBlur(cv2.warpPerspective(np.full(lab.shape[:2], 255, "uint8"), M, (1280, 1280)), (5, 5), 0)[..., None] / 255
        light = np.clip(cv2.GaussianBlur(img, (0, 0), 60).mean() / 170, .72, 1.0)      # match the room
        img = (img * (1 - mask) + warped * light * mask).astype("uint8")
        if extra == "crop":
            img = cv2.resize(img[90:1190, 90:1190], (1280, 1280), interpolation=cv2.INTER_CUBIC)
        if extra == "blur":
            kern = np.zeros((61, 61), "float32")
            kern[30] = 1 / 61
            img = cv2.filter2D(cv2.GaussianBlur(img, (0, 0), 7), -1, kern)
        fn = f"{po}_{k}.jpg"
        Image.fromarray(img).save(OUT / "photos" / fn, quality=88)
        files.append(fn)
        credits[fn] = {"original": row.original_file, "source": row.source, "license": row.license, "changes": "resized, printed label added" + {"blur": ", blurred", "crop": ", cropped"}.get(extra, "")}
    s["photos"] = files
(OUT / "deliveries.json").write_text(json.dumps(SETS, indent=1))
(OUT / "photo_credits.json").write_text(json.dumps(credits, indent=1))
(Path(__file__).parent / "demo_groups.txt").write_text("\n".join(sorted(used)) + "\n")
