import os
import asyncio
import time
from pathlib import Path
from dotenv import load_dotenv
from io import BytesIO
import httpx
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

load_dotenv(Path(__file__).resolve().parent / ".env")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
SAVE_DIR = Path(os.getenv("COFFEE_SAVE_DIR", str(Path.home() / "Desktop/coffee_pics")))
CAPTURE_TIMEOUT = float(os.getenv("CAPTURE_TIMEOUT_SECONDS", "60")) + 15
POLL_INTERVAL = 1
ALLOWED_USER_ID = int(os.getenv("TELEGRAM_ALLOWED_USER_ID", "0"))
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CLIENT_KEY = os.getenv("CLIENT_API_KEY", "")
if not BOT_TOKEN or ALLOWED_USER_ID <= 0 or len(CLIENT_KEY) < 32:
    raise RuntimeError("Configure Telegram token, allowed user ID and CLIENT_API_KEY in .env")

def authorized(update):
    return (update.effective_user is not None and update.effective_chat is not None
            and update.effective_chat.type == "private" and update.effective_user.id == ALLOWED_USER_ID)

def client():
    return httpx.AsyncClient(timeout=10, headers={"X-API-Key": CLIENT_KEY})

async def myid(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(f"Your Telegram user ID: {update.effective_user.id}")

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Access denied. Use /myid to identify your account.")
        return
    await update.message.reply_text("Coffee Machine Monitor\n\n/photo - Capture a fresh photograph\n/latest - Retrieve the latest photograph\n/status - Check backend and capture status")

async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Access denied.")
        return
    try:
        async with client() as c:
            response=await c.post(BACKEND_URL+"/capture/request")
            if response.status_code==409:
                await update.message.reply_text("A capture request is already active.")
                return
            response.raise_for_status()
            request_id=response.json()["request_id"]
            await update.message.reply_text("Capture requested. Waiting for the camera...")
            started=time.monotonic()
            while time.monotonic()-started<CAPTURE_TIMEOUT:
                await asyncio.sleep(POLL_INTERVAL)
                response=await c.get(BACKEND_URL+"/capture/status")
                response.raise_for_status()
                data=response.json()
                if data["request_id"]!=request_id:
                    await update.message.reply_text("Capture request changed or backend restarted.")
                    return
                if data["status"]=="failed":
                    await update.message.reply_text("Capture failed: "+str(data.get("error") or "Unknown error")+". You can retry /photo.")
                    return
                if data["status"]=="completed":
                    filename=data["filename"]
                    path=SAVE_DIR/Path(filename).name
                    if not path.is_file():
                        await update.message.reply_text("Capture completed, but image file is missing.")
                        return
                    with path.open("rb") as f:
                        await update.message.reply_document(document=f, filename=path.name, caption=(
                            "Fresh coffee machine photograph\n"
                            f"Received (UTC): {data.get('received_at')}\n"
                            f"Capture wait: {time.monotonic()-started:.1f} seconds"))
                    return
            await update.message.reply_text("Capture timed out. Check /status or /latest.")
    except (httpx.HTTPError,OSError):
        await update.message.reply_text("Backend communication failed. Check /status.")

async def latest(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Access denied.")
        return
    try:
        async with client() as c:
            r=await c.get(BACKEND_URL+"/image/latest")
            if r.status_code==404:
                await update.message.reply_text("No photograph available since backend startup.")
                return
            r.raise_for_status()
            await update.message.reply_document(document=BytesIO(r.content),filename="coffee_latest.png",caption="Latest received photograph")
    except httpx.HTTPError:
        await update.message.reply_text("Backend communication failed.")

async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not authorized(update):
        await update.message.reply_text("Access denied.")
        return
    try:
        async with client() as c:
            h=await c.get(BACKEND_URL+"/health"); h.raise_for_status()
            r=await c.get(BACKEND_URL+"/capture/status"); r.raise_for_status()
            d=r.json()
            await update.message.reply_text(
                "Backend: Online\n"
                f"Capture status: {d['status']}\n"
                f"Last completed request: {d.get('completed_at')}\n"
                f"Pico last contact (UTC): {d.get('device_last_seen')}\n"
                f"Pico: {'Recently seen' if d.get('device_recently_seen') else 'Not recently seen (may be capturing)'}"
                + (f"\nError: {d['error']}" if d.get("error") else ""))
    except httpx.HTTPError:
        await update.message.reply_text("Backend unavailable or authentication failed.")

def main():
    app=Application.builder().token(BOT_TOKEN).build()
    for name,handler in [("start",start),("myid",myid),("photo",photo),("latest",latest),("status",status)]:
        app.add_handler(CommandHandler(name,handler))
    app.run_polling(drop_pending_updates=True)

if __name__=="__main__":
    main()
