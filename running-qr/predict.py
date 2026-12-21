"""Predict running time for a route.
Usage:
  python predict.py --km 10 --dz -100          (distance in km, net elevation change in m)
  python predict.py --stream data/test_run_2026-12-18.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from running import predict_time, hms  # noqa: E402

ROOT = Path(__file__).parent
model = json.loads((ROOT / "model.json").read_text())

ap = argparse.ArgumentParser()
ap.add_argument("--km", type=float)
ap.add_argument("--dz", type=float, default=0.0, help="net elevation change, finish minus start (m)")
ap.add_argument("--stream", help="JSON file with distance/altitude streams")
args = ap.parse_args()

if args.stream:
    run = json.loads(Path(args.stream).read_text())["runs"][0]
    dist, dz = run["distance"][-1], run["altitude"][-1] - run["altitude"][0]
elif args.km:
    dist, dz = args.km * 1000, args.dz
else:
    ap.error("give --km (and --dz) or --stream")

total, flat = predict_time(model, dist, dz)
print(f"distance {dist/1000:.2f} km, net elevation change {dz:+.0f} m")
print(f"flat time       {hms(flat)}")
print(f"grade correction {total - flat:+.0f} s")
print(f"predicted time  {hms(total)}  (pace {hms(total / (dist / 1000))}/km)")
