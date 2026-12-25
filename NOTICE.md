# Credits

- **Box photos and training data:** 300 photos from two public datasets, CC BY 4.0: [New Box Dataset v1](https://universe.roboflow.com/damages-intact-box-dataset/new-box-dataset/dataset/1) by Damages Intact Box Dataset and [BoxCondition v1](https://universe.roboflow.com/ttttt-xe3am/boxcondition-sfato/dataset/1) by Ttttt. The selection, damage types and parcel groups come from [nurtikaga/parcel-defect-detection](https://github.com/nurtikaga/parcel-defect-detection). Only the CC BY photos were used, not that project's own phone photos. The demo photos in `data/photos` were resized, a printed label was added, and one was blurred and one cropped. Each source is listed in `data/photo_credits.json`.
- **Backbone:** MobileNetV3-Large with ImageNet weights from [timm](https://github.com/huggingface/pytorch-image-models), Apache 2.0, converted to ONNX (`model/eye.onnx`).
- **Text reading:** [RapidOCR](https://github.com/RapidAI/RapidOCR), Apache 2.0. **Codes:** [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp), Apache 2.0.

The code in this repository is MIT licensed.
