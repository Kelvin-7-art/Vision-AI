import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from io import BytesIO
from unittest.mock import patch
import numpy as np
import pandas as pd
from PIL import Image
from vision.core import *
from vision.models import load
from vision.evaluate import evaluate
from vision.reports import exports


class PlatformTests(unittest.TestCase):
    def test_demo_and_exports(self):
        im = decode((ROOT / "examples/sample-surface.png").read_bytes())
        out = load(INDUSTRY, DEMO)(im, 0.12)
        self.assertGreater(out.summary["flagged_area_percent"], 0)
        self.assertEqual(out.mask.size, im.size)
        event = record(INDUSTRY, DEMO, "<surface>.png", out, 0.2)
        docs = exports(event, out.image)
        self.assertEqual(json.loads(docs["json"])["analysis_id"], event["analysis_id"])
        self.assertIn(b"flagged_area_percent", docs["csv"])
        self.assertTrue(docs["pdf"].startswith(b"%PDF"))

    def test_bad_image(self):
        with self.assertRaises(OSError):
            decode(b"not-an-image")

    def test_segmentation_metrics(self):
        metrics, _ = evaluate(
            pd.DataFrame({"truth": [0, 1, 1], "prediction": [1, 1, 0]}), True
        )
        self.assertAlmostEqual(metrics["Foreground Dice"], 0.5)
        self.assertAlmostEqual(metrics["Foreground IoU"], 1 / 3)

    def test_missing_models(self):
        with TemporaryDirectory() as folder, patch(
            "vision.weights.MODELS", Path(folder)
        ):
            for module, model in [
                (INDUSTRY, "defects.pt"),
                (FARM, "weeds.pt"),
                (MRI, OPTIONS[MRI][0]),
            ]:
                with self.subTest(module=module), self.assertRaises(FileNotFoundError):
                    load(module, model)

    def test_pose_on_blank(self):
        out = load(POSE, OPTIONS[POSE][0])(Image.new("RGB", (240, 180)), 0.4)
        self.assertEqual(out.rows, [])

    def test_video_limit(self):
        import cv2
        from vision.video import process

        with TemporaryDirectory() as folder:
            path = Path(folder) / "clip.avi"
            wr = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60)
            )
            for level in (40, 70, 100):
                wr.write(np.full((60, 80, 3), level, np.uint8))
            wr.release()
            for limit, count, truncated in [(2, 2, True), (4, 3, False)]:
                _, out, sec, n, clip = process(
                    path.read_bytes(), surface, 0.12, limit, lambda n: None
                )
                self.assertEqual(n, count)
                self.assertEqual(out.summary["frame_limit_reached"], truncated)
                self.assertTrue(clip)

    def test_interface(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        for module in MODULES:
            app.radio(key="page").set_value(module).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
        app.radio(key="page").set_value(INDUSTRY).run()
        source = next(r for r in app.radio if r.label == "Input source")
        source.set_value("Example surface").run()
        next(b for b in app.button if b.label == "Run analysis").click().run()
        self.assertFalse(app.error)
        self.assertEqual(len(app.session_state["history"]), 1)
        self.assertEqual(app.session_state["result"][0]["model"], DEMO)

    def test_checkpoint_digest_gate(self):
        with TemporaryDirectory() as folder, patch(
            "vision.weights.MODELS", Path(folder)
        ):
            root = Path(folder)
            (root / "mri-validation.json").write_text(
                json.dumps(
                    dict(
                        validation_reference="test fixture",
                        modality="fixture",
                        population="fixture",
                        preprocessing="grayscale_uint8_div255",
                        held_out_dice=0,
                        mask_threshold=0.5,
                        sha256="wrong",
                    )
                )
            )
            (root / "mri-unet.onnx").write_bytes(b"mismatched weights")
            with self.assertRaisesRegex(ValueError, "digest"):
                load(MRI, OPTIONS[MRI][0])

    def test_autoencoder_roundtrip(self):
        from train_surface import train

        with TemporaryDirectory() as folder, patch(
            "train_surface.MODELS", Path(folder)
        ), patch("vision.weights.MODELS", Path(folder)):
            root = Path(folder)
            image = Image.new("RGB", (64, 64), "gray")
            image.save(root / "normal.png")
            train(root, 1)
            out = load(INDUSTRY, AE)(image, 0.1)
            self.assertEqual(out.mask.size, image.size)
            self.assertEqual(out.summary["mode"], "Uncalibrated residual map")
