# SmartScope AI - Advanced Student Score Prediction

An advanced web application for predicting student exam scores based on study habits, attendance, and previous performance using machine learning.

## Features

### 🎯 Single Prediction
- Predict individual student scores
- Input validation and error handling
- Real-time prediction with visual feedback

### 📊 Batch Prediction
- Upload CSV files for bulk predictions
- Automatic result formatting and display
- Support for multiple student records

### 📈 Analytics Dashboard
- Model performance metrics (R², MSE, MAE)
- Data insights and correlations
- Feature importance visualization
- Prediction history tracking

### 🤖 Advanced ML Pipeline
- Multiple model comparison (Random Forest, Linear Regression, SVR)
- Cross-validation for robust evaluation
- Automatic best model selection
- Model metrics and performance tracking

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Train the model:
   ```bash
   python src/train_model.py
   ```

4. Run the application:
   ```bash
   python app/app.py
   ```

5. Open your browser to `http://localhost:5000`

## API Endpoints

- `GET /` - Main application interface
- `POST /predict` - Single prediction endpoint
- `POST /api/predict` - JSON API for single prediction
- `POST /batch_predict` - Batch prediction from CSV upload
- `GET /model_metrics` - Model performance metrics
- `GET /data_insights` - Dataset insights and correlations
- `GET /prediction_history` - Recent prediction history

## Dataset Format

The application expects CSV files with the following columns:
- `hours_studied`: Hours studied per week (0-24)
- `attendance`: Attendance percentage (0-100)
- `previous_score`: Previous exam score (0-100)
- `target`: Actual exam score (for training)

## Model Training

The training pipeline:
1. Compares multiple algorithms
2. Uses cross-validation for evaluation
3. Selects the best performing model
4. Saves model and metrics for analysis

## Technologies Used

- **Backend**: Flask, scikit-learn
- **Frontend**: Bootstrap 5, Chart.js, Font Awesome
- **ML**: Random Forest, Linear Regression, SVR
- **Data**: pandas, numpy

## UI Enhancements

- Modern responsive design
- Interactive charts and visualizations
- Real-time form validation
- Tabbed interface for different features
- Mobile-friendly layout

## Future Enhancements

- User authentication and profiles
- Model retraining interface
- Advanced visualizations
- Export functionality
- API rate limiting