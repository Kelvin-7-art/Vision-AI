"""Run from project root with python -m examples.build_examples."""

from time import perf_counter
from PIL import Image, ImageDraw
from vision.core import ROOT, INDUSTRY, DEMO, record, surface
from vision.reports import exports


def build():
    folder = ROOT / "examples"
    im = Image.new("RGB", (480, 300), "#a6b3ba")
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle(
        (45, 42, 435, 258), radius=18, fill="#99a8b0", outline="#687780", width=3
    )
    for x, y in [(72, 68), (408, 68), (72, 230), (408, 230)]:
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#616e77")
    draw.line([(170, 120), (210, 132), (230, 140), (300, 160)], fill="#323d46", width=3)
    im.save(folder / "sample-surface.png")
    start = perf_counter()
    out = surface(im, 0.12)
    out.summary["residual_threshold"] = 0.12
    event = record(INDUSTRY, DEMO, "sample-surface.png", out, perf_counter() - start)
    for ext, data in exports(event, out.image).items():
        (folder / f"surface-report.{ext}").write_bytes(data)


if __name__ == "__main__":
    build()
