from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OBJECT, INDUSTRY, FARM, FACE, POSE, MRI = MODULES = (
    "Object detection",
    "Industrial inspection",
    "Smart agriculture",
    "Facial expression",
    "Human pose estimation",
    "Brain tumour segmentation",
)
DEMO = "Surface contrast demo"
AE = "Normal-sample autoencoder"
PLANT = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
EXPR = "trpakov/vit-face-expression"
OPTIONS = {
    OBJECT: [
        "yolo11n.pt",
        "yolo11s.pt",
        "yolov8n.pt",
        "yolov8s.pt",
        "SSD300",
        "Faster R-CNN",
    ],
    INDUSTRY: [DEMO, AE, "defects.pt"],
    FARM: [PLANT, "weeds.pt", "leaf-seg.pt"],
    FACE: [EXPR],
    POSE: ["MediaPipe Pose"],
    MRI: ["Validated U-Net (ONNX)"],
}
NOTES = {
    OBJECT: "Counts in video are observations per frame. A repeated appearance can contribute multiple observations.",
    INDUSTRY: "Appearance and lighting affect inspection. Confirm flagged regions against a product-specific standard.",
    FARM: "Predictions depend on crop, lighting and training data. Confirm suspected disease by inspecting the plant.",
    FACE: "Labels estimate visible facial expressions. They cannot establish a person's feelings or psychological state.",
    POSE: "Coordinates are normalized image coordinates. Occluded joints can be unreliable.",
    MRI: "Research and education only. This output cannot establish a diagnosis or guide treatment.",
}


@dataclass
class Output:
    image: Image.Image
    rows: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    mask: Image.Image | None = None


def decode(data, require_grayscale=False):
    with Image.open(BytesIO(data)) as source:
        if source.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Choose a JPEG, PNG or WebP image.")
        if source.width * source.height > 20_000_000:
            raise ValueError("Resize the image to 20 megapixels or fewer.")
        if require_grayscale and source.mode != "L":
            raise ValueError(
                "Use a prepared single-channel 8-bit MRI slice matching the validation protocol."
            )
        return ImageOps.exif_transpose(source).convert("RGB")


def png(im):
    buf = BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def surface(image, threshold, reconstruction=None):
    gray = image.convert("L")
    smooth = (
        reconstruction
        if reconstruction is not None
        else gray.filter(ImageFilter.GaussianBlur(4))
    )
    delta = (
        np.abs(np.asarray(gray, dtype=float) - np.asarray(smooth, dtype=float)) / 255
    )
    mask = delta > threshold
    tinted = np.asarray(image).copy()
    tinted[mask] = (0.4 * tinted[mask] + 0.6 * np.array([255, 70, 20])).astype("uint8")
    area = round(100 * float(mask.mean()), 3)
    label = (
        "Uncalibrated residual map"
        if reconstruction is not None
        else "Demo contrast map"
    )
    # Quality bands are illustrative; trained inspections need product-specific calibration.
    return Output(
        Image.fromarray(tinted),
        [],
        {
            "mode": label,
            "flagged_area_percent": area,
            "mean_residual": round(float(delta.mean()), 5),
            "illustrative_grade": (
                "FAIL" if area >= 5 else "WARNING" if area > 0 else "PASS"
            ),
        },
        Image.fromarray(mask.astype("uint8") * 255),
    )


def record(module, model, filename, out, seconds, frames=1, kind="image"):
    return dict(
        analysis_id=uuid4().hex,
        utc=datetime.now(timezone.utc).isoformat(),
        module=module,
        model=model,
        filename=filename,
        kind=kind,
        frames=frames,
        processing_seconds=seconds,
        frames_per_second=frames / max(seconds, 1e-9),
        predictions=out.rows,
        summary=out.summary,
        limitations=NOTES[module],
    )
