#!/usr/bin/env python3
"""Short-run evaluation of the existing authenticated coffee-monitor backend.

Run on the Mac that hosts server.py. No firmware or backend edits are needed.
Do not request photographs through Telegram during a test. Each attempt creates
one real camera capture and leaves the original files in coffee_pics.
"""
import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import time
from uuid import uuid4

import httpx
from dotenv import load_dotenv
from PIL import Image

load_dotenv(Path(__file__).resolve().parent / ".env")
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
SAVE_DIR = Path(os.getenv("COFFEE_SAVE_DIR", str(Path.home() / "Desktop/coffee_pics")))
OUTPUT_DIR = Path.home() / "Desktop/coffee_evaluation"
DEFAULT_COUNT = 10
DEFAULT_INTERVAL = 1.0
DEFAULT_POLL = 0.5
TARGET_SUCCESS_PCT = 95.0
TARGET_RESPONSE_S = 20.0

FIELDS = [
    "attempt", "started_at_utc", "request_id", "result", "error",
    "request_http_s", "observed_completion_s", "server_request_to_receipt_s",
    "total_validated_s", "poll_errors", "requested_at", "received_at",
    "filename", "width", "height", "mode", "png_bytes",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def duration(start):
    return round(time.monotonic() - start, 6)


def server_elapsed(start, end):
    try:
        a = datetime.fromisoformat(start)
        b = datetime.fromisoformat(end)
        seconds = (b-a).total_seconds()
        return round(seconds, 6) if seconds >= 0 else None
    except (ValueError, TypeError):
        return None


def verify_png(directory, filename):
    # The backend names a local file; never follow an arbitrary supplied path.
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ValueError("Invalid image filename")
    path = directory / filename
    if not path.is_file() or path.suffix.lower() != ".png":
        raise ValueError("Expected saved PNG is missing")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("File is not a PNG")
        image.verify()
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        if (width, height) != (240,160):
            raise ValueError(f"Unexpected image dimensions {width} x {height}")
        if image.mode not in ("RGB", "L"):
            raise ValueError(f"Unexpected image mode {image.mode}")
        return dict(width=width, height=height, mode=image.mode, png_bytes=path.stat().st_size)


async def attempt(client, number, directory, wait, poll, seen_files, seen_requests):
    """Return a row and whether it is unsafe to start another capture."""
    started = time.monotonic()
    row = dict.fromkeys(FIELDS, None)
    row.update(attempt=number, started_at_utc=utc_now(), result="failed", poll_errors=0)
    def finish(error, stop=False):
        row.update(error=error, total_validated_s=duration(started))
        return row, stop

    # A POST is never retried automatically: its outcome may be ambiguous.
    try:
        r = await client.post("/capture/request")
        row["request_http_s"] = duration(started)
        if r.status_code == 409:
            return finish("Another capture is already active; stop and inspect status", True)
        if r.status_code in (401,403):
            return finish("Client authentication failed", True)
        r.raise_for_status()
        data = r.json()
        rid = data["request_id"]
        if not isinstance(rid,str) or not rid or rid in seen_requests:
            return finish("Missing or repeated request ID", True)
        seen_requests.add(rid)
        row.update(request_id=rid, requested_at=data.get("requested_at"))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        return finish(f"Request creation uncertain ({type(e).__name__}); inspect /status", True)

    while time.monotonic()-started < wait:
        await asyncio.sleep(poll)
        try:
            r = await client.get("/capture/status")
            if r.status_code in (401,403):
                return finish("Client authentication failed during polling", True)
            r.raise_for_status()
            data = r.json()
            if data.get("request_id") != rid:
                return finish("Request ID changed or backend restarted", True)
            state = data.get("status")
            if state == "failed":
                return finish(str(data.get("error") or "Backend capture failed"))
            if state == "completed":
                row["observed_completion_s"] = duration(started)
                row["filename"] = data.get("filename")
                row["received_at"] = data.get("received_at") or data.get("completed_at")
                row["server_request_to_receipt_s"] = server_elapsed(row["requested_at"],row["received_at"])
                if row["filename"] in seen_files:
                    return finish("Duplicate filename returned for different captures", True)
                try:
                    row.update(verify_png(directory,row["filename"]))
                except (OSError,ValueError,TypeError) as e:
                    return finish(f"Image validation failed: {e}")
                seen_files.add(row["filename"])
                row["result"] = "passed"
                row["error"] = ""
                row["total_validated_s"] = duration(started)
                return row,False
            if state not in ("pending","capturing"):
                return finish(f"Unexpected backend state: {state}",True)
        except (httpx.HTTPError,ValueError,AttributeError,TypeError):
            row["poll_errors"] += 1
    return finish("Evaluator timed out; inspect status before any new capture", True)


def stats(values):
    if not values:
        return None
    values = sorted(values)
    return {
        "n":len(values), "mean":round(statistics.mean(values),6),
        "median":round(statistics.median(values),6),
        "min":round(values[0],6), "max":round(values[-1],6),
        "sample_sd":round(statistics.stdev(values),6) if len(values)>1 else None,
        "p95_nearest_rank":round(values[math.ceil(0.95*len(values))-1],6),
    }


def summarize(rows, planned, stop_reason):
    passed = [r for r in rows if r["result"]=="passed"]
    n=len(rows); k=len(passed)
    times=[r["observed_completion_s"] for r in passed]
    server_times=[r["server_request_to_receipt_s"] for r in passed if r["server_request_to_receipt_s"] is not None]
    rate=100*k/n if n else None
    # Wilson interval is descriptive, not a long-term reliability guarantee.
    ci=None
    if n:
        p=k/n; z=1.959963984540054; den=1+z*z/n
        center=(p+z*z/(2*n))/den
        half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
        ci=[round(max(0,center-half)*100,2),round(min(1,center+half)*100,2)]
    return dict(
        planned_attempts=planned, attempted=n, successful=k, failed=n-k,
        success_rate_percent=round(rate,2) if rate is not None else None,
        wilson_95_percent_interval=ci,
        observed_success_target_met=(rate>=TARGET_SUCCESS_PCT) if rate is not None else None,
        observed_completion_seconds=stats(times),
        server_request_to_receipt_seconds=stats(server_times),
        total_validated_seconds=stats([r["total_validated_s"] for r in passed]),
        png_bytes=stats([r["png_bytes"] for r in passed]),
        successful_under_20_seconds=sum(t<TARGET_RESPONSE_S for t in times),
        successful_measurement_mean_under_20_seconds=(statistics.mean(times)<TARGET_RESPONSE_S) if times else None,
        stop_reason=stop_reason,
        limitations=["Short sequential test, not long-duration reliability.",
                     "Wilson interval assumes independent Bernoulli attempts; correlated failures may violate this assumption.",
                     "Observed completion includes API request and status polling delay.",
                     "Server receipt time excludes Telegram delivery; exact camera capture and transmission times are not separately measured.",
                     "Pico RAM usage is not reported by existing endpoints.",
                     "Small-sample p95 is descriptive and unstable."],
    )


async def run(client, directory, output, count, interval, wait, poll):
    output.mkdir(parents=True,exist_ok=False)
    rows=[]; seen_files=set(); seen_requests=set(); stop_reason="completed planned run"
    try:
        h=await client.get("/health")
        h.raise_for_status()
        state=await client.get("/capture/status")
        state.raise_for_status()
        if state.json().get("status") in ("pending","capturing"):
            stop_reason="Preflight: another capture is already active"
        else:
            print(f"Testing {count} captures. Do not request Telegram photos during the run.",flush=True)
            with (output/"captures.csv").open("w",newline="",encoding="utf-8") as file:
                writer=csv.DictWriter(file,fieldnames=FIELDS)
                writer.writeheader(); file.flush()
                for i in range(1,count+1):
                    print(f"[{i}/{count}] Requesting photograph...",flush=True)
                    row,stop=await attempt(client,i,directory,wait,poll,seen_files,seen_requests)
                    rows.append(row); writer.writerow(row); file.flush()
                    if row["result"]=="passed":
                        print(f"  PASS | {row['observed_completion_s']:.2f} s | {row['filename']}",flush=True)
                    else:
                        print(f"  FAIL | {row['error']}",flush=True)
                    if stop:
                        stop_reason=row["error"]; break
                    if i<count: await asyncio.sleep(interval)
    except (httpx.HTTPError,ValueError) as e:
        stop_reason=f"Preflight or API failure: {type(e).__name__}"
    except asyncio.CancelledError:
        stop_reason="Interrupted; current request may still be active"
    finally:
        report=summarize(rows,count,stop_reason)
        report["poll_interval_seconds"]=poll
        report["interval_between_attempts_seconds"]=interval
        report["capture_wait_seconds"]=wait
        (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        timing=report["observed_completion_seconds"]
        lines=[f"Planned: {count}; attempted: {report['attempted']}; passed: {report['successful']}; failed: {report['failed']}",
               f"Observed success rate: {report['success_rate_percent']}%",
               f"95% Wilson interval: {report['wilson_95_percent_interval']}%",
               f"Observed 95% target met: {report['observed_success_target_met']}",
               f"Stopped: {stop_reason}"]
        if timing:
            lines += [f"Mean observed completion: {timing['mean']:.3f} s",
                      f"Median: {timing['median']:.3f} s; range: {timing['min']:.3f}–{timing['max']:.3f} s",
                      f"Sample SD: {timing['sample_sd']} s; p95 (nearest rank): {timing['p95_nearest_rank']} s",
                      f"Successful captures under 20 s: {report['successful_under_20_seconds']}/{report['successful']}"]
        lines += ["",*report["limitations"]]
        (output/"summary.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
        print("\n"+"\n".join(lines)+f"\nResults: {output}",flush=True)
    return report


async def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=DEFAULT_COUNT,help="Number of captures (default 10)")
    parser.add_argument("--interval",type=float,default=DEFAULT_INTERVAL,help="Pause between attempts in seconds")
    parser.add_argument("--poll",type=float,default=DEFAULT_POLL,help="Status polling interval in seconds")
    parser.add_argument("--output",type=Path,default=OUTPUT_DIR,help="Parent directory for timestamped run folders")
    parser.add_argument("--save-dir",type=Path,default=SAVE_DIR,help="Backend image directory on this Mac")
    args=parser.parse_args()
    if args.count<1 or args.interval<0 or args.poll<=0:
        parser.error("Use positive count and poll times; interval must be nonnegative")
    key=os.getenv("CLIENT_API_KEY","")
    if len(key)<32:
        parser.error("CLIENT_API_KEY is missing or too short in .env")
    if not args.save_dir.is_dir():
        parser.error(f"Image directory is missing: {args.save_dir}. Start the backend first.")
    wait=float(os.getenv("CAPTURE_TIMEOUT_SECONDS","60"))+15
    output=args.output.expanduser()/("run_"+datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid4().hex[:6])
    async with httpx.AsyncClient(base_url=BACKEND_URL.rstrip("/"),headers={"X-API-Key":key},
                                 timeout=10,trust_env=False) as client:
        return await run(client,args.save_dir.expanduser(),output,args.count,args.interval,wait,args.poll)


if __name__=="__main__":
    try:
        summary=asyncio.run(main())
        if summary["attempted"]!=summary["planned_attempts"] or summary["failed"]:
            raise SystemExit(1)
    except KeyboardInterrupt:
        print("Interrupted. Check /status before requesting another capture.")
        raise SystemExit(130)
