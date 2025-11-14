Attrition RandomForest frontend files
Files included:
 - attrition_model.pkl         : joblib dump containing model, feature_names, target_names, metadata
 - app.py                   : minimal Flask app to serve predictions
 - feature_columns.json     : JSON schema with feature names
 - requirements.txt
How to run locally:
  pip install -r requirements.txt
  python app.py
Example JSON POST:
  curl -X POST -H "Content-Type: application/json" -d '{"features": {"sepal length (cm)": 35, "sepal width (cm)": 5000, ...}}' http://127.0.0.1:5000/predict
