from io import BytesIO
from xml.sax.saxutils import escape
import json
import pandas as pd
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage
from .core import png


def exports(event, image=None):
    """CSV repeats metadata so a single prediction row can be traced to its run."""
    metadata = {k: v for k, v in event.items() if k not in ("predictions", "summary")}
    summary = json.dumps(event["summary"], ensure_ascii=False)
    frame = pd.DataFrame(
        [
            {**metadata, "summary": summary, **row}
            for row in event["predictions"] or [{}]
        ]
    )
    buf = BytesIO()
    styles = getSampleStyleSheet()
    story = [Paragraph("VisionAI analysis report", styles["Title"])]
    for key, value in metadata.items():
        if isinstance(value, float):
            value = f"{value:.4f}"
        story.append(
            Paragraph(
                f"<b>{escape(key.replace('_',' ').title())}</b> {escape(str(value))}",
                styles["BodyText"],
            )
        )
    story += [Spacer(1, 10), Paragraph("Analysis summary", styles["Heading2"])]
    for key, value in event["summary"].items():
        story.append(
            Paragraph(
                f"<b>{escape(key.replace(chr(95),chr(32)).capitalize())}</b> {escape(str(value))}",
                styles["BodyText"],
            )
        )
    story.append(Spacer(1, 10))
    if image is not None:
        ratio = min(6 * inch / image.width, 3 * inch / image.height)
        story.append(
            PDFImage(
                BytesIO(png(image)),
                width=image.width * ratio,
                height=image.height * ratio,
            )
        )
    for row in event["predictions"][:100]:
        story.append(
            Paragraph(escape(json.dumps(row, ensure_ascii=False)), styles["BodyText"])
        )
    if len(event["predictions"]) > 100:
        story.append(
            Paragraph(
                "First 100 predictions shown. CSV and JSON include all observations.",
                styles["BodyText"],
            )
        )
    SimpleDocTemplate(buf).build(story)
    return {
        "json": json.dumps(event, ensure_ascii=False, indent=2).encode(),
        "csv": frame.to_csv(index=False).encode(),
        "pdf": buf.getvalue(),
    }
