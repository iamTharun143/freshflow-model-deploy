"""FastAPI visible condition assessments for a locked, measured model."""
from contextlib import asynccontextmanager
import hmac
from io import BytesIO
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError


MAX_BYTES = 8 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 16_000_000
DATASET_TYPES = set("apple banana bell-pepper bitter-gourd carrot cucumber grape grapes guava jujube kaki lime mango orange papaya peach pear pomegranate potato strawberry tomato watermelon".split())
RELEASE = Path(os.environ.get("FRESHFLOW_MODEL_LOCK", "ai/checkpoints/release/model-lock.json"))


@asynccontextmanager
async def lifespan(app):
    app.state.release = None
    if RELEASE.is_file():
        import torch
        from model import ConditionModel, preprocessing

        torch.set_num_threads(int(os.environ.get("FRESHFLOW_CPU_THREADS", "4")))
        lock = json.loads(RELEASE.read_text(encoding="utf-8"))
        checkpoint = torch.load(RELEASE.parent / lock["checkpoint"], weights_only=True, map_location="cpu")
        config = checkpoint["config"]
        if config != lock["config"] and json.loads(json.dumps(config)) != lock["config"]:
            raise RuntimeError("Locked settings differ from checkpoint configuration")
        model = ConditionModel(config["architecture"], len(config["produce"]), config["multitask"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        app.state.release = lock, model, preprocessing(config["size"])
    yield


app = FastAPI(title="FreshFlow AI", lifespan=lifespan)


@app.get("/health")
def health():
    release = app.state.release
    return {"ready": release is not None, "model": release[0]["run"] if release else None}


@app.post("/assess")
def assess(
    produce: str = Form(max_length=60),
    photo: UploadFile = File(),
    x_freshflow_key: str = Header(default=""),
):
    key = os.environ.get("FRESHFLOW_MODEL_KEY", "")
    if key and not hmac.compare_digest(key, x_freshflow_key):
        raise HTTPException(401, "unauthorized")
    result = {"produce": produce, "scope": "visible_condition", "staff_confirmation_required": True}
    if produce not in DATASET_TYPES:
        return {**result, "status": "manual_review", "reason": "unsupported_produce"}
    if app.state.release is None:
        return {**result, "status": "manual_review", "reason": "model_unavailable"}
    lock, model, transform = app.state.release
    products = lock["config"]["produce"]
    if produce not in products:
        return {**result, "status": "manual_review", "reason": "unsupported_produce"}
    import torch
    from model import CONDITIONS, load_image

    raw = photo.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "photo_too_large")
    try:
        image = load_image(BytesIO(raw))
        if image.width * image.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions exceed limit")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "invalid_photo") from error
    with torch.inference_mode():
        condition, _ = model(transform(image).unsqueeze(0), torch.tensor([products.index(produce)]))
        confidence, index = condition.softmax(1)[0].max(0)
    result.update(confidence=float(confidence), model=lock["run"])
    if confidence < lock["threshold"]:
        return {**result, "status": "retake_or_manual_review", "reason": "low_confidence"}
    return {**result, "status": "assessed", "condition": CONDITIONS[int(index)]}
