from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import io

import cv2
import numpy as np

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
SAVE_PATH = BASE_DIR / "reference.jpg"

MAX_SIZE = 10 * 1024 * 1024  # 10 MB
FACE_CHECK_SIDE = 1280       # face_node shrinks the reference to this too (reference_max_side)

# Same detector family as face_node (DeepFace's "opencv" backend is OpenCV's Haar cascade).
FACE_CASCADE = cv2.CascadeClassifier(str(BASE_DIR / "haarcascade_frontalface_default.xml"))


def count_faces(image):
    """Faces OpenCV finds in a PIL RGB image (shrunk to FACE_CHECK_SIDE first)."""
    scale = min(1.0, FACE_CHECK_SIDE / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    grey = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return len(FACE_CASCADE.detectMultiScale(grey, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)))


@app.post("/upload-photo")
async def upload_photo(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png", "image/heic"):
        raise HTTPException(400, "Unsupported image type")

    content = await file.read(MAX_SIZE + 1)

    if len(content) > MAX_SIZE:
        raise HTTPException(413, "Image exceeds 10 MB")

    try:
        image = Image.open(io.BytesIO(content))
        image.load()
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "Invalid image")

    # A photo without a face would start a round that can never end in "found you" (face_node finds
    # nothing to compare with), and saving it starts the hiding countdown (run_demo.sh). Refuse it
    # here instead, so the phone says the upload failed and the old photo stays.
    if FACE_CASCADE.empty():
        print("api.py: haarcascade_frontalface_default.xml not loaded: photo saved without a face check")
    else:
        faces = count_faces(image)
        if faces == 0:
            raise HTTPException(422, "No face found in the photo: take one facing the camera")
        print(f"api.py: photo with {faces} face(s) accepted")

    # Always save as JPEG, including images from an iPhone. Write then rename, so face_node and
    # run_demo.sh never see half a file.
    tmp = SAVE_PATH.with_suffix(".tmp.jpg")
    image.save(tmp, format="JPEG", quality=95)
    tmp.replace(SAVE_PATH)

    return {
        "success": True,
        "filename": SAVE_PATH.name,
        "faces": faces if not FACE_CASCADE.empty() else None,
    }
