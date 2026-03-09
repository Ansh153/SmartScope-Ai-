from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os
import json
from datetime import datetime
from sklearn.metrics import mean_squared_error, r2_score

app = Flask(__name__)

# Load model and data
model_path = os.path.join("models", "model.pkl")
model = pickle.load(open(model_path, "rb"))

# Load dataset for analysis
data_path = os.path.join("data", "dataset.csv")
data = pd.read_csv(data_path)

# File to store prediction history
HISTORY_FILE = os.path.join("data", "prediction_history.json")

def load_prediction_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_prediction_history(history):
    os.makedirs("data", exist_ok=True)
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        hours = float(request.form["hours"])
        attendance = float(request.form["attendance"])
        previous = float(request.form["previous"])

        # Validate inputs
        if not (0 <= hours <= 24):
            return render_template("index.html", prediction_text="Error: Hours must be between 0 and 24", error=True)
        if not (0 <= attendance <= 100):
            return render_template("index.html", prediction_text="Error: Attendance must be between 0 and 100", error=True)
        if not (0 <= previous <= 100):
            return render_template("index.html", prediction_text="Error: Previous score must be between 0 and 100", error=True)

        features = np.array([[hours, attendance, previous]])
        prediction = model.predict(features)[0]

        # Round to 2 decimal places
        rounded_prediction = round(prediction, 2)

        # Save to history
        history = load_prediction_history()
        history_entry = {
            "timestamp": datetime.now().isoformat(),
            "inputs": {"hours": hours, "attendance": attendance, "previous": previous},
            "prediction": rounded_prediction
        }
        history.append(history_entry)
        # Keep only last 10 predictions
        if len(history) > 10:
            history = history[-10:]
        save_prediction_history(history)

        return render_template("index.html", prediction_text=f"Predicted Score: {rounded_prediction}", success=True)

    except ValueError:
        return render_template("index.html", prediction_text="Error: Please enter valid numeric values", error=True)
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}", error=True)

@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json()
        hours = float(data["hours"])
        attendance = float(data["attendance"])
        previous = float(data["previous"])

        features = np.array([[hours, attendance, previous]])
        prediction = model.predict(features)[0]

        return jsonify({
            "prediction": round(prediction, 2),
            "status": "success"
        })
    except Exception as e:
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 400

@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # Read CSV file
        df = pd.read_csv(file)

        # Validate columns
        required_columns = ["hours_studied", "attendance", "previous_score"]
        if not all(col in df.columns for col in required_columns):
            return jsonify({"error": "CSV must contain columns: hours_studied, attendance, previous_score"}), 400

        # Make predictions
        features = df[required_columns].values
        predictions = model.predict(features)

        # Add predictions to dataframe
        df["predicted_score"] = np.round(predictions, 2)

        # Convert to dict for JSON response
        results = df.to_dict("records")

        return jsonify({
            "predictions": results,
            "count": len(results),
            "status": "success"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/model_metrics")
def model_metrics():
    try:
        # Calculate metrics using the training data (simplified)
        X = data.drop("target", axis=1)
        y = data["target"]

        predictions = model.predict(X)
        mse = mean_squared_error(y, predictions)
        r2 = r2_score(y, predictions)

        # Feature importance (for RandomForest)
        if hasattr(model, 'feature_importances_'):
            feature_importance = {
                "hours_studied": float(model.feature_importances_[0]),
                "attendance": float(model.feature_importances_[1]),
                "previous_score": float(model.feature_importances_[2])
            }
        else:
            feature_importance = {"message": "Feature importance not available for this model type"}

        return jsonify({
            "mean_squared_error": mse,
            "r2_score": r2,
            "feature_importance": feature_importance,
            "dataset_size": len(data),
            "model_type": type(model).__name__
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/prediction_history")
def prediction_history():
    try:
        history = load_prediction_history()
        return jsonify({"history": history})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/data_insights")
def data_insights():
    try:
        insights = {
            "total_samples": len(data),
            "average_score": float(data["target"].mean()),
            "score_range": {
                "min": float(data["target"].min()),
                "max": float(data["target"].max())
            },
            "correlations": {
                "hours_score": float(data["hours_studied"].corr(data["target"])),
                "attendance_score": float(data["attendance"].corr(data["target"])),
                "previous_score": float(data["previous_score"].corr(data["target"]))
            }
        }
        return jsonify(insights)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)