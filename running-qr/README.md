# Running time prediction with Householder QR

Code and data for the IF2123 paper "Predicting Personal Running Time on Bandung Routes Using
Least-Squares Distance and Grade Models with QR Decomposition" (Muhammad Rafiif Ansyadya, 13525037).

Requirements: Python 3 and NumPy (`pip install numpy`).

## Data (`data/`)
- `best_efforts.csv`: Strava best efforts 400 m to 10 km. `time_clean_s` is the training set
  (four efforts from the 28 Oct 2026 run with a GPS glitch replaced by the next best effort).
- `train_streams.json`: six Bandung road runs, time/distance/altitude streams (100 points per run).
- `test_run_2026-12-18.json`: the 21.5 km ITB Ganesha -> ITB Jatinangor run. Not used in training.

## Steps
```
python train.py          # fit both models with Householder QR, writes model.json
python evaluate.py       # test run, leave-one-out, check vs numpy, Gram-Schmidt vs Householder
python predict.py --km 10 --dz -100
python predict.py --stream data/test_run_2026-12-18.json
python run_testcases.py  # test cases for the demo
```

## Files
- `src/linalg_qr.py`: Householder QR, back substitution, least squares with standard errors,
  classical and modified Gram-Schmidt.
- `src/running.py`: segmentation into 100 m pieces, the two models, route prediction.
