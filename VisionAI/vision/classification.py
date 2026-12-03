import numpy as np
from PIL import ImageDraw
from .core import EXPR, PLANT, Output


def classifier(model):
    import cv2
    from transformers import pipeline

    pipe = pipeline("image-classification", model=model, device=-1)
    face = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    def infer(im, threshold):
        regions = [(0, 0, im.width, im.height)]
        if model == EXPR:
            regions = face.detectMultiScale(
                cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY), 1.1, 5
            )
        rendered = im.copy()
        draw = ImageDraw.Draw(rendered)
        rows = []
        for x, y, w, h in regions:
            box = [int(v) for v in (x, y, x + w, y + h)]
            prediction = pipe(im.crop(box), top_k=1)[0]
            score = float(prediction["score"])
            label = prediction["label"] if score >= threshold else "Below threshold"
            rows.append(dict(label=label, confidence=score, box=box))
            draw.rectangle(box, outline="cyan", width=3)
            draw.text(
                (x + 4, y + 4),
                f"{label} {score:.0%}",
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )
        summary = {"regions": len(rows)}
        if model == PLANT:
            label = rows[0]["label"]
            summary["health"] = (
                "uncertain"
                if label == "Below threshold"
                else "healthy" if "healthy" in label.lower() else "suspected disease"
            )
            summary["field_check"] = (
                "Inspect other leaves on the same plant and compare symptoms with a local crop guide."
            )
        return Output(rendered, rows, summary)

    return infer
