import hashlib
import json
import numpy as np
from PIL import Image
from .core import Output
from .weights import required


def segmenter():
    import onnxruntime as ort

    card = json.loads(required("mri-validation.json").read_text())
    path = required("mri-unet.onnx")
    for key in (
        "validation_reference",
        "population",
        "modality",
        "preprocessing",
        "sha256",
    ):
        if not isinstance(card.get(key), str) or not card[key].strip():
            raise ValueError(f"Validation record is missing {key}.")
    if (
        card["preprocessing"] != "grayscale_uint8_div255"
        or not 0 <= float(card["held_out_dice"]) <= 1
    ):
        raise ValueError("Incompatible preprocessing or validation metric.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != card["sha256"]:
        raise ValueError("Checkpoint digest does not match the validation record.")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    batch, channel, h, w = inp.shape
    if channel != 1 or not all(isinstance(v, int) and v > 0 for v in (h, w)):
        raise ValueError("Expected fixed spatial dimensions and one grayscale channel.")
    cutoff = float(card["mask_threshold"])
    if not 0 < cutoff < 1:
        raise ValueError("Invalid validated mask threshold.")

    def infer(im, threshold):
        gray = im.convert("L").resize((w, h), Image.Resampling.BILINEAR)
        pred = session.run(
            None, {inp.name: np.asarray(gray, dtype="float32")[None, None] / 255}
        )[0]
        if (
            pred.shape != (1, 1, h, w)
            or not np.isfinite(pred).all()
            or pred.min() < 0
            or pred.max() > 1
        ):
            raise ValueError(
                "Expected a finite sigmoid probability map shaped [1,1,H,W]."
            )
        mask = Image.fromarray((pred[0, 0] >= cutoff).astype("uint8") * 255).resize(
            im.size, Image.Resampling.NEAREST
        )
        overlay = Image.composite(
            Image.blend(im, Image.new("RGB", im.size, "red"), 0.45), im, mask
        )
        return Output(
            overlay,
            [],
            {
                "segmented_pixels": int(np.count_nonzero(mask)),
                "threshold": cutoff,
                "mean_foreground_probability": (
                    float(pred[pred >= cutoff].mean())
                    if (pred >= cutoff).any()
                    else None
                ),
                "validation_reference": card["validation_reference"],
                "modality": card["modality"],
            },
            mask,
        )

    return infer
