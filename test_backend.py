"""Offline backend tests: no Pico, Telegram token, or real photos required."""
import asyncio
import importlib
import os
from io import BytesIO
from tempfile import TemporaryDirectory
from PIL import Image
import httpx

async def run():
    with TemporaryDirectory() as tmp:
        os.environ.update(DEVICE_API_KEY="d"*48, CLIENT_API_KEY="c"*48, COFFEE_SAVE_DIR=tmp, CAPTURE_TIMEOUT_SECONDS="60")
        s=importlib.import_module("server")
        ckey={"X-API-Key":"c"*48}; dkey={"X-API-Key":"d"*48}
        transport=httpx.ASGITransport(app=s.app)
        def expect(r,n):
            assert r.status_code==n,(r.status_code,r.text)
            return r
        async with httpx.AsyncClient(transport=transport,base_url="http://test") as c:
            expect(await c.get("/health"),401)
            expect(await c.get("/health",headers=ckey),200)
            expect(await c.get("/device/request",headers=ckey),401)
            expect(await c.post("/capture/request",headers=dkey),401)
            expect(await c.get("/image/latest",headers=ckey),404)
            a=expect(await c.post("/capture/request",headers=ckey),200).json()
            rid=a["request_id"]
            expect(await c.post("/capture/request",headers=ckey),409)
            poll=expect(await c.get("/device/request",headers=dkey),200).json()
            assert poll=={"capture":True,"request_id":rid}
            state=expect(await c.get("/capture/status",headers=ckey),200).json()
            assert state["device_recently_seen"]
            buf=BytesIO(); Image.new("RGB",(240,160),(20,30,40)).save(buf,format="PPM")
            payload=buf.getvalue()
            endpoint="/image/upload?request_id="+rid
            expect(await c.post(endpoint,headers=ckey,content=payload),401)
            expect(await c.post(endpoint,headers=dkey,content=b"invalid"),400)
            expect(await c.post(endpoint,headers=dkey,content=b"x"*500001),413)
            first=expect(await c.post(endpoint,headers=dkey,content=payload),200).json()
            retry=expect(await c.post(endpoint,headers=dkey,content=payload),200).json()
            assert first==retry
            assert len(list(s.SAVE_DIR.glob("*.png")))==1
            expect(await c.post(endpoint,headers=dkey,content=payload+b"x"),409)
            status=expect(await c.get("/capture/status",headers=ckey),200).json()
            assert status["status"]=="completed" and status["received_at"]
            latest=expect(await c.get("/image/latest",headers=ckey),200)
            assert Image.open(BytesIO(latest.content)).size==(240,160)
            a=expect(await c.post("/capture/request",headers=ckey),200).json()
            s.deadline=0
            status=expect(await c.get("/capture/status",headers=ckey),200).json()
            assert status["status"]=="failed"
            expect(await c.post("/image/upload?request_id="+a["request_id"],headers=dkey,content=payload),409)
            a=expect(await c.post("/capture/request",headers=ckey),200).json()
            buf=BytesIO(); Image.new("L",(240,160),25).save(buf,format="PPM")
            expect(await c.post("/image/upload?request_id="+a["request_id"],headers=dkey,content=buf.getvalue()),200)
            print("PASS: missing/wrong keys, role separation, capture lifecycle, duplicate upload, bad image, oversize, PNG retrieval, expiry, retry and grayscale.")
if __name__=="__main__":
    asyncio.run(run())
