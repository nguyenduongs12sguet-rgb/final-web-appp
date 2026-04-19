from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from model_service import RiceYieldPredictor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = Path("C:/Users/ht/LTSM ARIMA/Rice_Yield_LSTM_Ready_To_Train.csv")
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

app = Flask(
    __name__,
    static_folder=str(STATIC_DIR),
    static_url_path="/static",
    template_folder=str(TEMPLATES_DIR),
)
app.json.ensure_ascii = False
predictor = RiceYieldPredictor(DATA_PATH, ARTIFACTS_DIR, time_steps=3)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/overview")
def api_overview():
    return jsonify(predictor.get_overview())


@app.get("/api/districts")
def api_districts():
    return jsonify({"districts": predictor.get_districts()})


@app.get("/api/districts/<int:district_code>/context")
def api_district_context(district_code: int):
    try:
        return jsonify(predictor.get_district_context(district_code))
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    district_code = payload.get("district_code")
    overrides = payload.get("features", {})
    if district_code is None:
        return jsonify({"error": "district_code is required"}), 400

    try:
        result = predictor.predict(int(district_code), overrides)
        return jsonify(result)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
