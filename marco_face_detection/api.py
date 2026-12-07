from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import io

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent
SAVE_PATH = BASE_DIR / "reference.jpg"

MAX_SIZE = 10 * 1024 * 1024  # 10 MB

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

    # Always save as JPEG, including images from an iPhone.
    image.save(SAVE_PATH, format="JPEG", quality=95)

    return {
        "success": True,
        "filename": SAVE_PATH.name
    }
