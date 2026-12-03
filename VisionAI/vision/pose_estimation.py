import numpy as np
from PIL import Image
from .core import Output


def pose():
    import mediapipe as mp

    p = mp.solutions.pose
    net = p.Pose(
        static_image_mode=True, model_complexity=1, min_detection_confidence=0.5
    )

    def infer(im, threshold):
        result = net.process(np.asarray(im))
        canvas = np.array(im)
        rows = []
        if result.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                canvas, result.pose_landmarks, p.POSE_CONNECTIONS
            )
            for i, point in enumerate(result.pose_landmarks.landmark):
                if point.visibility >= threshold:
                    rows.append(
                        dict(
                            label=p.PoseLandmark(i).name,
                            x=point.x,
                            y=point.y,
                            z=point.z,
                            confidence=point.visibility,
                        )
                    )
        points = {r["label"]: r for r in rows}
        posture = "Insufficient visible joints"
        if all(k in points for k in ("LEFT_SHOULDER", "LEFT_HIP")):
            a, b = points["LEFT_SHOULDER"], points["LEFT_HIP"]
            posture = (
                "Torso mainly vertical"
                if abs(a["y"] - b["y"]) * im.height > abs(a["x"] - b["x"]) * im.width
                else "Torso mainly horizontal"
            )
        return Output(
            Image.fromarray(canvas),
            rows,
            {"visible_landmarks": len(rows), "posture": posture},
        )

    return infer
