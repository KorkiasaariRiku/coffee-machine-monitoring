"""Authenticated, single-device local monitoring API."""
import os
import secrets
import hashlib
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import FileResponse
from PIL import Image

load_dotenv(Path(__file__).resolve().parent / ".env")
DEVICE_KEY = os.getenv("DEVICE_API_KEY", "")
CLIENT_KEY = os.getenv("CLIENT_API_KEY", "")
if min(len(DEVICE_KEY), len(CLIENT_KEY)) < 32 or DEVICE_KEY == CLIENT_KEY:
    raise RuntimeError("Set distinct DEVICE_API_KEY and CLIENT_API_KEY (32+ characters)")

SAVE_DIR = Path(os.getenv("COFFEE_SAVE_DIR", str(Path.home() / "Desktop/coffee_pics")))
SAVE_DIR.mkdir(parents=True, exist_ok=True)
MAX_IMAGE_SIZE = 500_000
CAPTURE_TIMEOUT = float(os.getenv("CAPTURE_TIMEOUT_SECONDS", "60"))
DEVICE_ONLINE_WINDOW = 20
app = FastAPI(title="Coffee Machine Monitoring API", docs_url=None, redoc_url=None, openapi_url=None)

capture_request = dict(request_id=None, status="idle", requested_at=None,
                       completed_at=None, filename=None, error=None, received_at=None)
deadline = None
last_seen = None
last_seen_mono = None
latest_image = None
latest_receipt = None
latest_digest = None

def now():
    return datetime.now(timezone.utc).isoformat()

def authenticate(request, key):
    value = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(value.encode(), key.encode()):
        raise HTTPException(401, "Invalid API credentials")

def client_auth(request: Request):
    authenticate(request, CLIENT_KEY)

def device_auth(request: Request):
    authenticate(request, DEVICE_KEY)

def seen():
    global last_seen, last_seen_mono
    last_seen, last_seen_mono = now(), time.monotonic()

def expire():
    if capture_request["status"] in ("pending", "capturing") and deadline is not None and time.monotonic() >= deadline:
        capture_request.update(status="failed", error="Capture deadline exceeded",
                               completed_at=None)

def status_data():
    expire()
    return {**capture_request, "device_last_seen": last_seen,
            "device_recently_seen": last_seen_mono is not None and time.monotonic()-last_seen_mono <= DEVICE_ONLINE_WINDOW}

@app.get("/", dependencies=[Depends(client_auth)])
async def root():
    return {"service": "Coffee Machine Monitoring", "status": "running"}

@app.get("/health", dependencies=[Depends(client_auth)])
async def health():
    return {"status": "ok", "timestamp": now()}

@app.post("/device/status", dependencies=[Depends(device_auth)])
async def device_status(data: dict):
    seen()
    return {"status": "received", "timestamp": now()}

@app.post("/capture/request", dependencies=[Depends(client_auth)])
async def request_capture():
    global deadline
    expire()
    if capture_request["status"] in ("pending", "capturing"):
        raise HTTPException(409, "Capture request already active")
    capture_request.update(request_id=uuid4().hex, status="pending", requested_at=now(),
                           completed_at=None, filename=None, error=None, received_at=None)
    deadline = time.monotonic() + CAPTURE_TIMEOUT
    return status_data()

@app.get("/device/request", dependencies=[Depends(device_auth)])
async def device_request():
    seen()
    expire()
    if capture_request["status"] in ("pending", "capturing"):
        capture_request["status"] = "capturing"
        return {"capture": True, "request_id": capture_request["request_id"]}
    return {"capture": False, "request_id": None}

@app.get("/capture/status", dependencies=[Depends(client_auth)])
async def capture_status():
    return status_data()

@app.post("/image/upload", dependencies=[Depends(device_auth)])
async def image_upload(request: Request, request_id: str):
    global latest_image, latest_receipt, latest_digest
    seen()
    expire()
    data = bytearray()
    if request_id != capture_request["request_id"] or capture_request["status"] not in ("pending", "capturing", "completed"):
        raise HTTPException(409, "Invalid or inactive capture request")
    async for chunk in request.stream():
        if len(data)+len(chunk)>MAX_IMAGE_SIZE:
            raise HTTPException(413, "Image too large")
        data.extend(chunk)
    if not data:
        raise HTTPException(400, "Empty image")
    expire()
    if request_id != capture_request["request_id"]:
        raise HTTPException(409, "Capture request changed")
    digest = hashlib.sha256(data).hexdigest()
    if capture_request["status"] == "completed":
        if latest_receipt and latest_receipt["request_id"] == request_id and digest == latest_digest:
            return latest_receipt.copy()
        raise HTTPException(409, "Conflicting duplicate upload")
    if capture_request["status"] not in ("pending", "capturing"):
        raise HTTPException(409, "Capture request expired")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != "PPM" or image.mode not in ("RGB", "L") or image.size != (240,160):
                raise ValueError("Expected 240 x 160 RGB PPM or grayscale PGM")
            image.load()
            width,height = image.size
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            original = SAVE_DIR / ("coffee_"+stamp+(".pgm" if image.mode=="L" else ".ppm"))
            png = SAVE_DIR / ("coffee_"+stamp+".png")
            original.write_bytes(data)
            image.save(png, format="PNG")
    except (OSError,ValueError) as error:
        raise HTTPException(400, "Invalid image or storage failure") from error
    latest_image = png
    receipt = {"status":"received","request_id":request_id,"bytes":len(data),
               "width":width,"height":height,"filename":png.name}
    latest_receipt, latest_digest = receipt, digest
    received = now()
    capture_request.update(status="completed", completed_at=received, received_at=received, filename=png.name)
    return receipt.copy()

@app.get("/image/latest", dependencies=[Depends(client_auth)])
async def get_latest_image():
    if latest_image is None or not latest_image.exists():
        raise HTTPException(404,"No image available since backend startup")
    return FileResponse(latest_image, media_type="image/png")
