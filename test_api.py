import requests
import json

# Test the SmartScope AI API endpoints

BASE_URL = "http://localhost:5000"

def test_single_prediction():
    """Test single prediction via API"""
    data = {
        "hours": 6,
        "attendance": 90,
        "previous": 80
    }

    response = requests.post(f"{BASE_URL}/api/predict", json=data)
    if response.status_code == 200:
        result = response.json()
        print("✅ Single Prediction API:")
        print(f"   Input: {data}")
        print(f"   Prediction: {result['prediction']}")
        print()
    else:
        print(f"❌ Single Prediction API failed: {response.status_code}")

def test_model_metrics():
    """Test model metrics endpoint"""
    response = requests.get(f"{BASE_URL}/model_metrics")
    if response.status_code == 200:
        metrics = response.json()
        print("✅ Model Metrics:")
        print(f"   Model Type: {metrics['model_type']}")
        print(f"   R² Score: {metrics['r2_score']:.4f}")
        print(f"   Dataset Size: {metrics['dataset_size']}")
        print()
    else:
        print(f"❌ Model Metrics API failed: {response.status_code}")

def test_data_insights():
    """Test data insights endpoint"""
    response = requests.get(f"{BASE_URL}/data_insights")
    if response.status_code == 200:
        insights = response.json()
        print("✅ Data Insights:")
        print(f"   Total Samples: {insights['total_samples']}")
        print(f"   Average Score: {insights['average_score']:.2f}")
        print(f"   Score Range: {insights['score_range']['min']:.1f} - {insights['score_range']['max']:.1f}")
        print()
    else:
        print(f"❌ Data Insights API failed: {response.status_code}")

def test_prediction_history():
    """Test prediction history endpoint"""
    response = requests.get(f"{BASE_URL}/prediction_history")
    if response.status_code == 200:
        history = response.json()
        print("✅ Prediction History:")
        print(f"   Total Predictions: {len(history['history'])}")
        if history['history']:
            latest = history['history'][-1]
            print(f"   Latest: {latest['prediction']} (H:{latest['inputs']['hours']}, A:{latest['inputs']['attendance']}, P:{latest['inputs']['previous']})")
        print()
    else:
        print(f"❌ Prediction History API failed: {response.status_code}")

if __name__ == "__main__":
    print("🧠 Testing SmartScope AI API Endpoints\n")

    try:
        test_model_metrics()
        test_data_insights()
        test_single_prediction()
        test_prediction_history()

        print("🎉 All API tests completed!")

    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to the server. Make sure the Flask app is running on http://localhost:5000")
    except Exception as e:
        print(f"❌ Test failed with error: {e}")