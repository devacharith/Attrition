"""
Minimal Flask app to serve the Attrition RandomForest model.

Run:
  pip install -r requirements.txt
  python app.py

Endpoints:
 - GET  /        -> simple HTML form for testing
 - POST /predict -> accepts JSON {"features": {"feature_name": value, ...}} or list {"features": [v1, v2, ...]}
"""
from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np
import json

MODEL_PATH = "attrition_model.pkl"
FEATURES_PATH = "feature_columns.json"

app = Flask(__name__)

# load model + metadata
data = joblib.load(MODEL_PATH)
model = data["model"]
feature_meta = data.get("feature_names") or []
target_names = data.get("target_names") or None

# if feature meta is in a separate json, try that too
try:
    with open(FEATURES_PATH, "r") as f:
        schema = json.load(f)
        feature_list = [f0["name"] for f0 in schema.get("features", [])] if "features" in schema else feature_meta
except Exception:
    feature_list = feature_meta

if not feature_list:
    raise RuntimeError("Feature list is empty. Populate feature_columns.json with feature names.")

HTML_FORM = """
<!doctype html>
<title>Attrition RF demo</title>
<h1>Attrition RandomForest - quick test</h1>
<form method="post" action="/predict">
  {% for fname in feature_list %}
    <label>{{fname}}: <input step="any" name="{{fname}}" required></label><br>
  {% endfor %}
  <button type="submit">Predict</button>
</form>
"""

@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_FORM, feature_list=feature_list)

@app.route("/predict", methods=["POST"])
def predict():
    # Accept JSON {"features": {"Age": 35, ...}} or {"features": [v1,v2,...]} or form fields
    if request.is_json:
        payload = request.get_json()
        features = payload.get("features", None)
        if features is None:
            return jsonify({"error": "JSON must contain 'features' key (dict or list)"}), 400
        if isinstance(features, dict):
            # order features according to feature_list
            try:
                row = [float(features[k]) for k in feature_list]
            except Exception as e:
                return jsonify({"error": "Missing or invalid feature in JSON dict", "details": str(e)}), 400
        else:
            # assume list
            try:
                row = [float(x) for x in features]
            except Exception as e:
                return jsonify({"error": "Invalid feature list", "details": str(e)}), 400
    else:
        # form: read by feature name
        row = []
        for fname in feature_list:
            v = request.form.get(fname)
            if v is None:
                return jsonify({"error": f"Missing form field '{fname}'"}), 400
            try:
                row.append(float(v))
            except:
                return jsonify({"error": f"Invalid numeric value for field '{fname}'"}), 400

    arr = np.array(row, dtype=float).reshape(1, -1)
    try:
        pred_idx = int(model.predict(arr)[0])
    except Exception as e:
        return jsonify({"error": "Model prediction failed", "details": str(e)}), 500

    proba = model.predict_proba(arr).tolist()[0] if hasattr(model, "predict_proba") else None
    result = {
        "prediction_index": pred_idx,
        "prediction_label": target_names[pred_idx] if target_names and len(target_names) > pred_idx else str(pred_idx),
        "probabilities": proba,
        "features": dict(zip(feature_list, row))
    }
    return jsonify(result)

if __name__ == "__main__":
    # Not for production. Use gunicorn/uvicorn + reverse proxy for production deployments.
    app.run(host="0.0.0.0", port=5000, debug=True)
