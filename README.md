# Dock Witness

**[Open the live app](https://manasi-dock-witness.streamlit.app)** · [![CI](https://github.com/ManasiRawas/dock-witness/actions/workflows/ci.yml/badge.svg)](https://github.com/ManasiRawas/dock-witness/actions/workflows/ci.yml)

**Prove what arrived, before anyone argues about it.** A delivery comes in crushed and two boxes short. The supplier blames the driver, the driver blames the warehouse. Dock Witness turns photos into a priced claim with evidence, and says so when a photo is not good enough.

![A damaged delivery](docs/delivery.png)

## What it does

1. **Refuses bad photos.** Too dark, blurred, too small, or not a parcel: it asks for another one.
2. **Finds damage** and outlines where. If it is not sure, it hands the box to a person.
3. **Reads the label.** Code first, printed text if the code is torn.
4. **Counts boxes by label**, so photographing one box twice does not make two. Your own count is the second witness, and the two must agree.
5. **Compares with the order** and prices what is missing or damaged.
6. **Writes the claim** and packs the original photos with SHA-256 fingerprints.
7. **Tells the control tower.** One click opens the shortage in [Control Tower: Live Fire](https://github.com/ManasiRawas/control-tower-live-fire), which works out the effect on production.

Try **your own box** with your phone camera. Then try to fool it.

## How often is it right?

300 real box photos, 100 damaged, each judged by a model that never saw that parcel:

| | Forced to answer | Allowed to say "not sure" |
|---|---|---|
| Right when it answers | 90% | **97%** |
| Damaged boxes called fine | 18 of 100 | **4 of 100** |
| Photos handed to a person | 0% | 27% |

AUC is 0.97. All 4 misses are **wet stains**: a stain changes colour, not shape. It finds dents, tears and crushed corners well.

![Accuracy](docs/accuracy.png)

## What went wrong on the way

- **The label fooled the model.** A white sticker on a stained box turned "not sure" into "no damage". The app now covers its own label before judging. On 120 photos that cut changed verdicts from 13% to 8%.
- **Counting shapes was the wrong idea.** Boxes hide each other in a pile. Warehouses count labels, so this does too.

## Design choices

- **Small and local.** A pretrained MobileNetV3 with one trained layer, 12 MB, well under a second per photo on an ordinary processor. No photo goes to an outside AI service.
- **Only the last layer is trained.** With 300 photos, fine-tuning the whole network would mostly memorise them. The same layer, applied cell by cell, gives the outline.
- **"No damage seen", never "undamaged".** The photo shows one side of six.
- **The letter is a template.** Every number comes from the order and the labels, so nothing can be invented.

## Run it

```bash
pip install -r requirements-dev.txt
streamlit run app.py
pytest -q          # 14 tests
```

Training needs `torch`, `timm` and the photos listed in [NOTICE.md](NOTICE.md): `python train/train.py PHOTO_DIR WEIGHTS.pth`.

**Limits:** 300 photos is a small set. The decision limits were set on the same test photos, so expect slightly worse results on a new dock. The demo orders are invented, and their boxes are public photos with a label added.

---
Built by **Manasi Rawas** · [LinkedIn](https://linkedin.com/in/manasi-rawas-analytics) · [GitHub](https://github.com/ManasiRawas) · Photo and model credits in [NOTICE.md](NOTICE.md)
