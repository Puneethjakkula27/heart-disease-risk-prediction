"""Inference helper used by the app and by scripts."""
import joblib
import pandas as pd

from common import FEATURES, MODEL_PATH

_bundle = None


def predict_patient(patient: dict) -> dict:
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{k: patient.get(k, float("nan")) for k in FEATURES}])
    prob = float(_bundle["model"].predict_proba(row)[0, 1])
    thr = _bundle["threshold"]
    band = "High" if prob >= thr else "Moderate" if prob >= thr / 2 else "Low"
    return {"probability": prob, "flagged": prob >= thr, "band": band, "threshold": thr}


if __name__ == "__main__":
    demo = dict(age=58, sex=1, cp=4, trestbps=140, chol=240, fbs=0, restecg=2,
                thalach=122, exang=1, oldpeak=2.0, slope=2, ca=2, thal=7)
    print(predict_patient(demo))
