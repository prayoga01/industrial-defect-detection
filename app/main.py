from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from app.detector import DefectDetector

MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Industrial Defect Detection API")
detector = DefectDetector()


@app.get("/health")
def health():
    return {"status": "ok", "category": detector.category}


@app.post("/inspect")
def inspect(file: UploadFile):
    """Upload a photo of a metal nut and get ACCEPT or REJECT."""
    if file.size > MAX_BYTES:
        raise HTTPException(413, "The photo is larger than 10 MB.")
    try:
        image = Image.open(file.file)
        image.load()
    except Exception:
        raise HTTPException(400, "The file is not a valid photo.")
    return detector.inspect(image)
