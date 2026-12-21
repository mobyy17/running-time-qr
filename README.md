# Running Time Prediction on Bandung Routes with Householder QR

Code, data, results, and paper for **IF2123 Linear Algebra and Geometry** — "Predicting Personal Running Time on Bandung Routes Using Least-Squares Distance and Grade Models with QR Decomposition" by Muhammad Rafiif Ansyadya (13525037).

The project fits two least-squares models from personal Strava data, both solved with a Householder QR decomposition written from scratch in Python/NumPy:

- **Distance model:** Riegel's power law `T = a * D^b`, fitted after a log transform to seven best efforts (400 m to 10 km).
- **Grade model:** `pace_i = a_run + beta * grade_i`, fitted to 351 segments of 100 m from six Bandung road runs.

## Results

| Quantity | Value |
|---|---|
| Riegel exponent `b` | 1.188 (SE 0.023) |
| Grade effect `beta` | 847 s/km per unit grade (~8.5 s/km per 1% grade) |
| Out-of-sample 21.5 km run | predicted 3:04:30 vs actual 3:00:04 (+2.5%) |
| QR least squares vs `numpy.linalg.lstsq` | max difference 5.8e-12 |
| Test cases | 13/13 PASS |

## Repository structure

```
.
├── docs/
│   ├── makalah.pdf          # paper (9 pages)
│   ├── makalah.tex          # LaTeX source
│   ├── video_script.md      # 17–19 minute video script + test case explanations
│   └── figures/             # paper figures
├── running-qr/
│   ├── src/
│   │   ├── linalg_qr.py     # Householder QR, back substitution, least squares, Gram-Schmidt
│   │   └── running.py       # segmentation, models, prediction
│   ├── data/
│   │   ├── best_efforts.csv
│   │   ├── train_streams.json
│   │   └── test_run_2026-12-18.json
│   ├── train.py             # fit both models -> model.json
│   ├── evaluate.py          # out-of-sample, leave-one-out, numerical checks
│   ├── predict.py           # CLI prediction
│   ├── run_testcases.py     # 13 test cases
│   ├── testcases.json
│   ├── model.json
│   └── README.md
├── .gitignore
└── LICENSE
```

## Quick start

Requirements: Python 3 and NumPy (`pip install numpy`).

```bash
cd running-qr
python train.py                                  # fit models, writes model.json
python evaluate.py                               # evaluation and numerical checks
python run_testcases.py                          # 13 test cases
python predict.py --km 10 --dz -100              # distance in km, net elevation change in m
python predict.py --stream data/test_run_2026-12-18.json
```

## Paper and video

- Paper: [docs/makalah.pdf](docs/makalah.pdf)
- LaTeX source: [docs/makalah.tex](docs/makalah.tex)
- Video script: [docs/video_script.md](docs/video_script.md)

## Data

All data comes from the author's personal Strava records; `train_streams.json` holds six Bandung road runs and `test_run_2026-12-18.json` holds the held-out 21.5 km ITB Ganesha to ITB Jatinangor run. Elevation values are Strava's corrected basemap elevation.

## License

MIT — see [LICENSE](LICENSE). The paper text is (c) 2026 Muhammad Rafiif Ansyadya.
