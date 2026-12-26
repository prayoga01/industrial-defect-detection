import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGE_SIZE = 256
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


class DefectDetector:
    def __init__(self, model_dir=MODEL_DIR):
        settings = json.loads((model_dir / "limit.json").read_text())
        self.category = settings["category"]
        self.limit = settings["limit"]
        self.session = ort.InferenceSession(
            str(model_dir / "defect_detector.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def prepare(self, image):
        """Same steps as in the notebooks: RGB, 256 x 256, values from 0 to 1."""
        image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        return (np.asarray(image, dtype="float32") / 255).transpose(2, 0, 1)[None]

    def inspect(self, image):
        score_map, score = self.session.run(None, {"image": self.prepare(image)})
        score = float(score)
        return {
            "decision": "REJECT" if score > self.limit else "ACCEPT",
            "score": round(score, 3),
            "limit": round(self.limit, 3),
        }
