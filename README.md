
LIVE DEM0:https://heart-disease-risk-prediction-puneeth.streamlit.app/
# Heart Disease Risk Prediction - end-to-end ML pipeline

Tabular ML project: data acquisition -> cleaning -> leakage-safe preprocessing -> model selection
-> probability calibration -> recall-targeted threshold -> external validation -> Streamlit app.

## Quick start
```bash
pip install -r requirements.txt
python train.py          # downloads UCI data (4 hospitals), trains, writes outputs/
pytest -q                # unit tests
streamlit run app.py     # interactive risk predictor
```
Offline? Download the UCI/Kaggle CSV and run `python train.py --csv heart.csv`
(UCI coding: cp 1-4, slope 1-3, thal 3/6/7; target > 0 = disease).

## Design decisions (why this is not a toy notebook)
| Decision | Reason |
|---|---|
| 4 UCI sites combined (~900 patients), duplicates removed | More data; the popular 1025-row Kaggle copy contains many duplicate rows that inflate accuracy |
| All preprocessing inside a sklearn `Pipeline` | No train/test leakage; same code at train and inference |
| Missing-value indicators | Missingness of `ca`/`thal` is informative |
| Compare LR / SVM / RF / GBM / soft-voting ensemble with repeated stratified CV | Mean +/- std, not one lucky split |
| Probability calibration (sigmoid) + Brier score | Output is a usable risk probability, not just a label |
| Threshold chosen on out-of-fold predictions for >= 90% recall | Missing a patient costs more than a false alarm |
| Leave-one-site-out validation | Tests generalisation to an unseen hospital |
| Bootstrap 95% CIs on the held-out test set | Honest uncertainty with a small dataset |
| Permutation importance | Model-agnostic explanation |

## Results
_Fill in after running `python train.py` (copy from `outputs/metrics.json`)._
| Metric | Value |
|---|---|
| CV ROC-AUC | |
| Test ROC-AUC (95% CI) | |
| Test recall / precision | |
| Leave-one-site-out AUC | |

## Limitations
Small, old, single-source data; not a medical device; not validated prospectively.
