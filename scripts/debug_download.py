"""ECMWF Open Data connectivity / download smoke test.

Usage:
  set EC_SOURCE=google (optional: ecmwf|aws|azure|google)
  .venv/Scripts/python.exe test_download.py [step] [params]
"""
import os
import sys
import time
from pathlib import Path

from ecmwf.opendata import Client

resol = "0p1"
step = int(sys.argv[1]) if len(sys.argv) > 1 else 0
params = sys.argv[2].split(",") if len(sys.argv) > 2 else ["2t"]
source = os.getenv("EC_SOURCE", "ecmwf")
out = Path(__file__).parent / f"test_{source}_sfc_{step:02d}.grib2"

client = Client(source=source, model="ifs", resol=resol)

t0 = time.time()
init_dt = client.latest(type="fc", step=0, levtype="sfc", param="2t")
print(f"[latest:{source}] init={init_dt.isoformat()} ({time.time()-t0:.1f}s)", flush=True)

t0 = time.time()
client.retrieve(
    date=init_dt.strftime("%Y%m%d"),
    time=init_dt.hour,
    type="fc",
    step=step,
    levtype="sfc",
    param=params,
    target=str(out),
)
dt = time.time() - t0
size = out.stat().st_size
print(f"[retrieve:{source}] step={step} params={params} -> {out.name} size={size/1e6:.2f} MB in {dt:.1f}s ({size/1e6/dt:.2f} MB/s)")
with open(out, "rb") as f:
    magic = f.read(4)
print(f"[magic] {magic!r} (GRIB expected)")
