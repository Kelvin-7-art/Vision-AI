# VisionAI

For Streamlit Community Cloud, follow [DEPLOY.md](DEPLOY.md), select Python 3.12 and use VisionAI/app.py as the main file. Application source is in the VisionAI directory.

A Streamlit research workspace for six computer vision tasks. Each completed run records its model, input name, UTC timestamp, inference time and predictions. The dashboard starts empty and updates from the current session. Model downloads happen on demand.

## Run locally

Use 64-bit **Python 3.11 or 3.12**. A CPU is sufficient. The pinned MediaPipe release constrains the Python versions. Allow several GB for Python packages and model caches.

```bash
cd VisionAI
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux, use this activation command instead
# source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On a CPU-only Linux machine, installing matching CPU wheels for PyTorch first can reduce download size. The tested pair was torch 2.6.0 and torchvision 0.21.0.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

Open the local URL printed by Streamlit. For a first run without a model download, open **Industrial inspection → Surface contrast demo → Example surface → Run analysis**. Change the residual threshold and run again to see which marks cross the threshold. The generated surface is a synthetic fixture. Example reports under `examples/` come from running this exact pipeline.

## Model setup

| Module | Model source and input | Output and interpretation |
|---|---|---|
| Object detection | Ultralytics YOLO11 or YOLOv8 nano/small, or Torchvision SSD300 and Faster R-CNN. The first run fetches official weights. Supply a downloaded YOLO checkpoint under its listed filename in the project root for offline use. | COCO boxes, labels, confidence and counts. The video tracking option uses an isolated YOLO tracker for each clip. Counts aggregate frame observations. |
| Industrial inspection | Built-in contrast demo, normal-sample autoencoder, or a trained Ultralytics detection checkpoint supplied as `models/defects.pt`. | Demo and autoencoder show residual masks and affected pixel fraction. Their PASS/WARNING/FAIL bands illustrate how a grading rule works and require calibration. The detector names defect categories from its weights. |
| Smart agriculture | Leaf classifier downloads from Hugging Face. Supply a weed-only detector as `models/weeds.pt` for field/drone images or an instance segmentation model as `models/leaf-seg.pt`. | The classifier expects a single leaf. Weed boxes and whole-image crop labels are distinct observations. For area measurements the segmenter must have classes named `leaf` (whole leaf) and `lesion`. The percentage is lesion pixels inside the union of leaf masks divided by leaf pixels. |
| Facial expression | OpenCV frontal-face cascade and a pretrained ViT classifier downloaded on first use. | One visible-expression estimate per detected face above the threshold. Low-confidence results are marked. Lighting, profile views and occlusion affect face detection. |
| Human pose | MediaPipe Pose, complexity 1, included with the pinned wheel. | Single-person skeleton, normalized landmark coordinates, landmark visibility and a simple 2D torso orientation estimate. The visibility slider filters the coordinate table. |
| Brain tumour segmentation | Operator-supplied validated 2D U-Net ONNX and matching validation record. | Binary mask, overlay and segmented pixel count. Research use only. The app cannot establish a clinical diagnosis. |

First-run downloads require internet access. For offline classifier use, run each once while connected, keep the Hugging Face cache, then launch with `HF_HUB_OFFLINE=1`. Torchvision uses its Torch Hub cache. Use model files from trusted sources. Review model and dataset licences for your deployment.

Model references: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [Torchvision detectors](https://docs.pytorch.org/vision/stable/models.html#object-detection), [plant classifier card](https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification), [facial expression classifier card](https://huggingface.co/trpakov/vit-face-expression), [MediaPipe Pose](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/pose.md).

### Industrial autoencoder

Split a product-specific dataset by physical item or production batch. Keep only normal, consistently aligned images in the training folder. Reserve independent normal and defective samples for calibration and testing.

```bash
python train_surface.py /path/to/normal-training-images --epochs 20
```

This writes `models/surface-ae.pt`, a TorchScript convolutional autoencoder. It learns grayscale 128 × 128 reconstructions. Choose **Normal-sample autoencoder** and adjust residual thresholds on a separate calibration set. The demo uses blurred grayscale values as its baseline and needs no training.

### MRI adapter contract

An operator must independently check the validation study, intended population, input modality, preprocessing and supported use before installing weights. The application verifies format and digest. It cannot verify the underlying study. No medical checkpoint or example medical prediction is bundled.

1. Export the independently validated 2D U-Net to `models/mri-unet.onnx`. Input is `[1,1,H,W]` float32. The input slice is an 8-bit grayscale raster converted to the fixed training resolution using bilinear resampling and divided by 255. The first output must be a sigmoid foreground probability map of the same dimensions.
2. Write `models/mri-validation.json` with **actual** values for these fields.

| Field | Required value |
|---|---|
| validation_reference | Reference to the held-out validation report for this specific checkpoint |
| population, modality | Study population and exact supported MRI sequence |
| preprocessing | `grayscale_uint8_div255` |
| held_out_dice | Measured value in [0, 1] on the documented held-out population |
| mask_threshold | Threshold in (0, 1) used in validation |
| sha256 | SHA-256 digest of the ONNX bytes |

3. Use only de-identified, prepared slices matching that contract. DICOM, NIfTI, volumetric and multi-sequence models require a separate adapter with matching preprocessing. Pixel area is a pixel count. Physical area requires original spacing.

## Data and evaluation

- [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) provides industrial anomaly images and masks.
- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) provides labelled leaf images. Field photographs can differ substantially from the training setting.
- [COCO](https://cocodataset.org/) provides object detection and human keypoint evaluation data.
- [BraTS](https://www.med.upenn.edu/cbica/brats2020/data.html) describes multimodal MRI data and access conditions. Training or validating a matching model requires a separate study.

Use **Model performance** to upload real held-out evaluation records. Classification expects CSV columns `truth,prediction` with one pair per independent example. Binary segmentation expects one 0/1 pair per aligned pixel. It pools pixels across the uploaded file. For per-patient Dice, upload one patient at a time. Classification reports macro-averaged precision, recall and F1. The confusion matrix uses true labels on rows. Detection accepts Ultralytics validation results.csv with `epoch`, `metrics/mAP50(B)` and/or `metrics/mAP50-95(B)`. Runtime charts report measured inference latency and FPS, excluding initial model load, decoding and report generation.

## Inputs, reports and privacy

JPEG, PNG, WebP, MP4 and AVI are supported. Still images are limited to 20 megapixels and uploads to 100 MB. Object and pose video processing starts with a 150-frame limit, adjustable under Settings. The output MP4 is silent and keeps the source frame rate. Reports identify truncation. The preview uses the first frame. Per-frame labels and tracking IDs appear in CSV and JSON. PDFs contain the preview and at most 100 prediction rows.

Image runs retain the most recent input and annotation in session memory while the module is open. Scalar history survives navigation during the session. Facial images are never written to disk by the app. Downloads are user-initiated. Uploaded clips use temporary files removed after processing. Camera snapshots and live feeds execute on the **Streamlit host**. Run locally when images must stay on your device.

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests cover page navigation, the demo through the UI, report exports, image validation, bounded video decoding and encoding, missing weights, MediaPipe inference, and segmentation metrics. For a manual check, upload a photo of a person or vehicle to Object detection, vary the threshold, and inspect the annotation and report. Use Human pose estimation on a full-body photo. Start Live camera from localhost or HTTPS, allow access and save a processed frame. Devices and browsers can require different camera permissions.

## Deployment

Run on a trusted host with Python 3.11/3.12, enough RAM for the selected models and writable model caches. On minimal Debian/Ubuntu images install OpenCV runtime libraries such as `libgl1` and `libglib2.0-0`. Linux MediaPipe additionally needs `libportaudio2` where it is absent. Use a persistent volume for model weights and caches. Install the dependencies as above, then run:

```bash
streamlit run app.py --server.address=0.0.0.0 --server.port=8501
```

For remote access place the service behind an authenticated HTTPS reverse proxy with WebSockets enabled. Browser camera access requires HTTPS or localhost. Configure WebRTC ICE servers for users behind NAT or restrictive firewalls using the `VISIONAI_ICE_SERVERS` environment variable, a JSON array of RTCIceServer objects. Use your deployment's STUN/TURN URLs and short-lived TURN credentials. No remote ICE service is configured by default. If camera access fails, use snapshot mode or upload a file.

## Extending the project

`vision/models.py` selects a backend. Each callable accepts a Pillow RGB image and threshold, and returns an `Output` with an annotated image, prediction rows, summary and optional mask. Register model names in `vision/core.py`. The UI, media processing and report generators share this representation. Cached inference is serialized per model to protect shared model state. Clip trackers are isolated. Domain-specific architectures, new weight formats and multimodal preprocessing require explicit adapters.
