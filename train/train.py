"""
Train the damage detector.

A MobileNetV3 pretrained on ImageNet turns a photo into a 16 x 16 grid of features. A linear layer on their
average says "damaged" or "intact", and the same layer applied to each cell shows where the damage is.
With 300 photos, training only that last layer is safer than fine-tuning the whole network.

Needs torch and timm, the 300 CC BY 4.0 photos and the timm weights (see README). Not needed to run the app.
    python train/train.py PHOTO_DIR WEIGHTS.pth
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
torch.set_num_threads(2)
SIZE, OUT = 512, Path(__file__).resolve().parents[1] / "model"
photos, weights = Path(sys.argv[1]), sys.argv[2]
m = pd.read_csv(photos / "manifest.csv")
y = (m.label == "damaged").astype(int).to_numpy()


class Eye(torch.nn.Module):
    """Photo (0..1, RGB) to feature grid."""

    def __init__(self):
        super().__init__()
        self.net = timm.create_model("mobilenetv3_large_100", pretrained=False)
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False))   # official timm release, SHA-256 starts with f55367f5
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, x):
        return self.net.forward_features((x - self.mean) / self.std)


def load(name, mirror):
    im = Image.open(photos / name).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
    return torch.from_numpy(np.asarray(ImageOps.mirror(im) if mirror else im).copy()).permute(2, 0, 1).float() / 255


eye = Eye().eval()
with torch.no_grad():
    F = [np.concatenate([eye(torch.stack([load(f, mir) for f in m.file[i:i + 10]])).mean((2, 3)).numpy() for i in range(0, len(m), 10)]) for mir in (False, True)]


def fit(rows):
    X = np.concatenate([F[0][rows], F[1][rows]])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(C=.03, class_weight="balanced", max_iter=4000).fit((X - mu) / sd, np.tile(y[rows], 2))
    w = lr.coef_[0] / sd
    return w, float(lr.intercept_[0] - mu @ w)


# honest scores: photos of the same parcel never sit on both sides
score = np.zeros((5, len(m)))
far = np.zeros((5, len(m)))
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
for seed in range(5):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(F[0], y, m.group_id):
        w, b = fit(tr)
        score[seed, te] = F[0][te] @ w + b
        far[seed, te] = 1 - np.sort(unit(F[0][te]) @ unit(F[0][tr]).T, 1)[:, -5:].mean(1)
s = score.mean(0)
p = 1 / (1 + np.exp(-s))

# two thresholds: act only where the model is reliable, ask a person in between
order = np.sort(np.unique(s))
hi = next(t for t in order if ((s >= t) & (y == 1)).sum() / max((s >= t).sum(), 1) >= .95)
lo = next(t for t in order[::-1] if ((s <= t) & (y == 0)).sum() / max((s <= t).sum(), 1) >= .97)
demo = set((Path(__file__).parent / "demo_groups.txt").read_text().split("\n"))
w, b = fit(np.flatnonzero(~m.group_id.isin(demo)))              # the demo parcels stay unseen
sure = (s >= hi) | (s <= lo)
right = ((s >= hi) & (y == 1)) | ((s <= lo) & (y == 0))
flat = (s > 0) == (y == 1)
report = {"photos": len(m), "parcels": int(m.group_id.nunique()), "auc": roc_auc_score(y, s), "auc_by_seed": [roc_auc_score(y, q) for q in score],
          "plain_accuracy": float(flat.mean()), "plain_missed": int(((s <= 0) & (y == 1)).sum()), "sure_share": float(sure.mean()), "sure_accuracy": float(right[sure].mean()),
          "sent_to_person": int((~sure).sum()), "missed_damage": int(((s <= lo) & (y == 1)).sum()), "false_alarm": int(((s >= hi) & (y == 0)).sum()), "damaged": int(y.sum()),
          "by_type": {t: {"photos": int((m.defect_type == t).sum()), "flagged": int(((s >= hi) & (m.defect_type == t)).sum()), "asked": int((~sure & (m.defect_type == t)).sum()),
                          "missed": int(((s <= lo) & (m.defect_type == t)).sum())} for t in sorted(m.defect_type.dropna().unique())}}
print(json.dumps(report, indent=1), "lo", lo, "hi", hi, "far 99%", np.quantile(far, .99), "max", far.max())
np.savez_compressed(OUT / "head.npz", w=w.astype("float32"), b=np.float32(b), lo=np.float32(lo), hi=np.float32(hi), bank=unit(F[0][~m.group_id.isin(demo)]).astype("float16"), far=np.float32(np.quantile(far, .995)))
(OUT / "report.json").write_text(json.dumps(report, indent=1))
pd.DataFrame({"file": m.file, "label": m.label, "defect_type": m.defect_type, "score": s, "sure": sure, "right": right}).to_csv(OUT / "held_out.csv", index=False)
torch.onnx.export(eye, torch.zeros(1, 3, SIZE, SIZE), OUT / "eye.onnx", input_names=["photo"], output_names=["grid"], opset_version=17, dynamo=False)
