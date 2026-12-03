from .core import DEMO, AE, FACE, FARM, POSE, surface
from .weights import required
from .classification import classifier
from .pose_estimation import pose
from .object_detection import detector, torchvision_detector
from .brain_tumour import segmenter
from PIL import Image
import numpy as np


def load(module, model, track=False):
    if model == DEMO:
        return surface
    if model == AE:
        import torch

        net = torch.jit.load(str(required("surface-ae.pt")), map_location="cpu").eval()

        def reconstruct(im, threshold):
            gray = np.asarray(im.convert("L").resize((128, 128)), dtype="float32") / 255
            with torch.inference_mode():
                rec = net(torch.from_numpy(gray)[None, None])[0, 0].clamp(0, 1).numpy()
            return surface(
                im,
                threshold,
                Image.fromarray((rec * 255).astype("uint8")).resize(im.size),
            )

        return reconstruct
    if model in ("SSD300", "Faster R-CNN"):
        return torchvision_detector(model)
    if model.endswith(".pt"):
        return detector(model, track)
    if module in (FACE, FARM):
        return classifier(model)
    if module == POSE:
        return pose()
    return segmenter()
