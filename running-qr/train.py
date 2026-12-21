"""Train both models on the training data and save model.json.
Usage: python train.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from running import load_best_efforts, load_runs, fit_riegel, fit_grade  # noqa: E402

ROOT = Path(__file__).parent

D, T, labels = load_best_efforts(ROOT / "data/best_efforts.csv")
riegel = fit_riegel(D, T)
print(f"Distance model (Riegel, clean best efforts, n={len(D)})")
print(f"  T = a * D^b   a = {riegel['a']:.4f}   b = {riegel['b']:.3f}  (SE {riegel['se_b']:.3f})")

runs = load_runs(ROOT / "data/train_streams.json")
grade = fit_grade(runs)
print(f"\nGrade model ({len(runs)} runs, {grade['n_segments']} segments of 100 m)")
print(f"  beta = {grade['beta']:.0f} s/km per unit grade (SE {grade['se_beta']:.0f})"
      f"  => {grade['beta']/100:.2f} s/km per 1% grade")
print(f"  grade range {100*grade['grade_min']:.1f}% to {100*grade['grade_max']:.1f}%")

model = {"riegel": riegel, "grade": grade}
(ROOT / "model.json").write_text(json.dumps(model, indent=2))
print("\nSaved model.json")
