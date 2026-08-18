# Batch converts SVO files from ZED camera to AVI.
# Uses identical naming format. Does not modify original drive location.

import os
import sys
import time
import shutil
import subprocess
import queue
import threading
import csv
import struct
from datetime import datetime
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor



# config
SRC = Path(r"H:\cohort 3_zed")  # input path to drive with SVO files
OUT = Path(r"E:\c3_behavior")  # output path; must have lots of free space 
EXE = r"C:\Program Files (x86)\ZED SDK\samples\bin\ZED_SVO_Export.exe"
SUBJECTS = ["Brook", "Caspian", "Edna", "Kenai", "Kylo", "Lars", "Nathanial", "Perses", "River", "Solange", "Tzatziki", "Yuzu",]
MODE = "1"
GPUS = [0, 1]  # CHANGE NUMBER OF GPUs BY MACHINE; runs on multiple GPUs in parallel for faster processing
PER_GPU = 3  # number of simultaneous SVO files to process per GPU
MIN_FREE_GB = 500  # minimum free space on output drive required
MAX_HOURS_PER_GB = 1.7  # kills hung exporter after n hours per GB file size


# safeguards
if not SRC.is_dir():  # checks source exists
    sys.exit(f"Source not found: {SRC}")
if not Path(EXE).is_file():  # checks SVO converting software exists
    sys.exit(f"Exporter not found: {EXE}")
if SRC.resolve() in (OUT.resolve(), *OUT.resolve().parents):  # ensures output is not inside source
    sys.exit("OUT must not be inside SRC")
if OUT.resolve() in (SRC.resolve(), *SRC.resolve().parents): # ensures source is not inside output
    sys.exit("SRC must not be inside OUT")
if not Path(OUT.drive + "\\").is_dir():
    sys.exit(f"Output drive not available: {OUT.drive}")



# write CSV manifest for record keeping
OUT.mkdir(parents=True, exist_ok=True)
manifest = OUT / f"manifest_{datetime.now():%Y%m%d_%H%M%S}.csv"
manifest.write_text("rel,status,minutes,src_gb,out_gb,fps,gpu\n", encoding="utf-8")
rec_lock = threading.Lock()

def avi_fps(p):  # frame rate from AVI header
    try:
        with open(p, "rb") as f:
            us = struct.unpack("<I", f.read(36)[32:36])[0]  # offset 32 microseconds per frame
        return round(1e6 / us, 2) if us else 0
    except Exception:  # safeguard against breaking conversion
        return 0
def avi_frames(p):  # frame count from AVI header
    try:
        with open(p, "rb") as f:
            return struct.unpack("<I", f.read(56)[48:52])[0] # offset 48 frame count
    except Exception: # safeguard against breaking conversion
        return 0

def record(*fields): # writes one line per file to manifest CSV
    with rec_lock:
        with open(manifest, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(fields)



# AVI write architecture
def out_dir(svo):  # builds path to output folder. named after SVO
    return OUT / svo.relative_to(SRC).parent / svo.stem

missing = [s for s in SUBJECTS if not (SRC / s).is_dir()]  # checks for typos in subject names
if missing:
    sys.exit("SUBJECTS folders not found under SRC: " + ", ".join(missing))
svos = []
for s in SUBJECTS:  # queues in listed order
    found = [p for p in (SRC / s).rglob("*") if p.suffix.lower() in (".svo", ".svo2")]
    svos += sorted(found, key=lambda p: p.name.lower())  # filename order within subject folder
    print(f" {s}: {len(found)} SVO")
dups = [str(d) for d, n in Counter(out_dir(p) for p in svos).items() if n > 1]
if dups:
    sys.exit("Two sources map to the same output folder:\n" + "\n".join(dups))
print(f"{len(svos)} SVO files found")



# preflight calibration check
serials = {p.name.split("_SN")[1].split("_")[0] for p in svos if "_SN" in p.name}
setdir = Path(r"C:\ProgramData\Stereolabs\settings")
missing_cal = [f"SN{s}" for s in serials if not (setdir / f"SN{s}.conf").is_file()]
if missing_cal:
    sys.exit("Missing ZED calibration file(s): " + ", ".join(missing_cal))



# GPU queue for parallel processing
slots = queue.Queue()   # worker borrows one GPU slot per file
for g in GPUS * PER_GPU:
    slots.put(g)
stop = threading.Event()  # prevents new conversions from starting on interrupt




# run ZED converter
def say(msg):
    print(msg + "\n", end="", flush=True)

def convert(svo):
    if stop.is_set():  # defines stop protocol; don't start new conversions if stopped
        return
    gpu = slots.get()  # borrow GPU slot for this conversion
    try:
        dest = out_dir(svo) / f"{svo.stem}.avi"  # final output name is same as SVO
        if dest.exists():  # skips if already converted
            if avi_frames(dest) > 0:  # checks AVI file header
                return
            dest.unlink()  # delete and redo if corrupt AVI
        need = max(MIN_FREE_GB, svo.stat().st_size / 1e9)
        if shutil.disk_usage(OUT.drive + "\\").free / 1e9 < need:  # must have enough free space
            say(f"SKIP (low disk): {svo.name}")  # moves on if not enough space
            record(svo.relative_to(SRC),"skipped-disk",0,  # writes to manifest CSV
                   round(svo.stat().st_size/1e9,2),0,0,gpu)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.parent / f"{svo.stem}.part.avi"  # temporary file while writing
        part.unlink(missing_ok=True)  # clears partial files from interrupted runs
        log = dest.parent / f"{svo.stem}.log"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))  # copy env and pin GPU
        say(f"[start] gpu{gpu} {svo.relative_to(SRC)}")  # short label for console output
        t0 = time.monotonic()  # start timer
        with open(log, "wb") as lf:
            try:
                r = subprocess.run([EXE, str(svo), str(part), MODE], env=env,
                                    stdout=lf,
                                    stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,
                                    timeout=3600 + svo.stat().st_size / 1e9 * MAX_HOURS_PER_GB * 3600)  # kills hung exporter
            except subprocess.TimeoutExpired:
                r = None  # failure conditions
        minutes = round((time.monotonic() - t0) / 60, 1)      
        text = log.read_bytes().decode("ascii", "ignore")  

        # DEFINES SUCCESS CONDITIONS:
        # must exit cleanly, have end of file message, no grab errors in log, and AVI finalized
        ok = (r is not None and r.returncode == 0
              and "SVO end has been reached" in text and "Grab Error" not in text
              and avi_frames(part) > 0) 
        fps = 0  # stays at 0 if conversion fails
        if ok:
            part.replace(dest)
            fps = avi_fps(dest)  # checks frame rate from finished file
            say(f"[ok] {dest} ({dest.stat().st_size / 1e9:.2f} GB, {fps} fps)")
            if fps == 25.0:  # notes when FPS below 25
                say(f" WARNING 25fps: {svo.name}")
        else:
            say(f"[FAIL] {svo.name} (see {log})")  # leaves partial file for inspection, deleted when re run
        record(svo.relative_to(SRC), "ok" if ok else "failed", minutes,
               round(svo.stat().st_size / 1e9, 2),
               round(dest.stat().st_size / 1e9, 2) if ok else 0, fps, gpu)
    except Exception as e:
        say(f"[ERROR] {svo.name}: {e}")
        if not Path(OUT.drive + "\\").is_dir() or not SRC.is_dir():  # stops if drive removed
            say("Drive Unavailable. Stopping Run.")
            stop.set()
        else:
            record(svo.relative_to(SRC), "error", 0, 0, 0, 0, gpu)
    finally:
        slots.put(gpu)


# conversions run in parallel on multiple GPUs
pool = ThreadPoolExecutor(len(GPUS) * PER_GPU)
futures = [pool.submit(convert, s) for s in svos]
try:
    while not all(f.done() for f in futures):
        time.sleep(1)
# configure interrupt; stops new conversions from starting
except KeyboardInterrupt:
    stop.set()
    print("\nInterrupted by user")
finally:
    pool.shutdown(cancel_futures=True)
print("Done.")

