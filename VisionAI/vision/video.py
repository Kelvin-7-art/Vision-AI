from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from collections import Counter
import cv2
import numpy as np
from PIL import Image
from .core import Output


def process(data, infer, threshold, limit, progress):
    """Decode a bounded clip, preserve source frame rate and clean up transient files."""
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "input"
        path.write_bytes(data)
        capture = cv2.VideoCapture(str(path))
        dest = Path(tmp) / "processed.mp4"
        writer = None
        rows, counts = [], Counter()
        seconds = 0
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(fps) or fps <= 0:
                fps = 25
            for idx in range(limit):
                ok, frame = capture.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                if h * w > 8_500_000:
                    raise ValueError("Reduce video dimensions to 4K or below.")
                if writer is None:
                    first = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    writer = cv2.VideoWriter(
                        str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                    )
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV could not open the MPEG-4 encoder.")
                start = perf_counter()
                out = infer(
                    Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), threshold
                )
                seconds += perf_counter() - start
                if idx == 0:
                    preview = out.image
                writer.write(cv2.cvtColor(np.array(out.image), cv2.COLOR_RGB2BGR))
                rows.extend(dict(frame=idx + 1, **row) for row in out.rows)
                counts.update(r["label"] for r in out.rows)
                progress(idx + 1)
            if writer is None:
                raise ValueError("No decodable video frames.")
            frames = idx + 1 if ok else idx
            truncated = frames == limit and capture.read()[0]
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        result = Output(
            preview,
            rows,
            {
                "observations": dict(counts),
                "frames_processed": frames,
                "frame_limit_reached": bool(truncated),
                "audio": "silent annotated video",
            },
        )
        return first, result, seconds, frames, dest.read_bytes()
