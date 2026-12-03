import numpy as np
from PIL import Image, ImageDraw
from .core import OPTIONS, OBJECT, Output
from .weights import required


def detector(model, track=False):
    from ultralytics import YOLO

    source = model if model in OPTIONS[OBJECT] else str(required(model))
    net = YOLO(source)

    def infer(im, threshold):
        kwargs = dict(conf=threshold, verbose=False)
        result = (
            net.track(im, persist=True, **kwargs)
            if track
            else net.predict(im, **kwargs)
        )[0]
        rows = []
        for box in result.boxes:
            row = dict(
                label=result.names[int(box.cls.item())],
                confidence=float(box.conf.item()),
                box=box.xyxy[0].int().tolist(),
            )
            if box.id is not None:
                row["track_id"] = int(box.id.item())
            rows.append(row)
        summary = {"detections": len(rows)}
        if model == "leaf-seg.pt" and result.masks is not None:
            # Contract: every instance is one whole leaf or one diseased region.
            import cv2

            masks = {
                key: np.zeros((im.height, im.width), np.uint8)
                for key in ("leaf", "lesion")
            }
            for polygon, row in zip(result.masks.xy, rows):
                if row["label"] in masks:
                    cv2.fillPoly(masks[row["label"]], [polygon.astype("int32")], 1)
            if masks["leaf"].any():
                summary["affected_leaf_area_percent"] = 100 * float(
                    (masks["leaf"] & masks["lesion"]).sum() / masks["leaf"].sum()
                )
        return Output(Image.fromarray(result.plot()[:, :, ::-1]), rows, summary)

    return infer


def torchvision_detector(name):
    import torch
    from torchvision.models import detection
    from torchvision.transforms.functional import to_tensor

    constructor, weights = (
        (detection.ssd300_vgg16, detection.SSD300_VGG16_Weights.DEFAULT)
        if name == "SSD300"
        else (
            detection.fasterrcnn_resnet50_fpn,
            detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        )
    )
    net = constructor(weights=weights).eval()

    def infer(im, threshold):
        with torch.inference_mode():
            detection_output = net([to_tensor(im)])[0]
        rendered = im.copy()
        draw = ImageDraw.Draw(rendered)
        rows = []
        for bbox, label, prob in zip(
            *(detection_output[k] for k in ("boxes", "labels", "scores"))
        ):
            if float(prob) < threshold:
                continue
            coords = bbox.int().tolist()
            category = weights.meta["categories"][int(label)]
            draw.rectangle(coords, outline="cyan", width=3)
            draw.text(
                tuple(coords[:2]),
                f"{category} {prob:.0%}",
                fill="white",
                stroke_width=1,
                stroke_fill="black",
            )
            rows.append(dict(label=category, confidence=float(prob), box=coords))
        return Output(rendered, rows, {"detections": len(rows)})

    return infer
