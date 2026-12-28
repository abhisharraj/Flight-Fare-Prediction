# Flight Fare Prediction ✈️

An end-to-end Machine Learning project that predicts airline ticket prices using XGBoost and Streamlit.

## Tech Stack
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

## Project Workflow
1. Data Cleaning and Preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Categorical Encoding
5. Model Training using XGBoost
6. Hyperparameter Tuning using RandomizedSearchCV
7. Model Evaluation
8. Streamlit Web Application

## Model Performance

| Metric | Baseline XGBoost | Tuned XGBoost |
|---|---:|---:|
| MSE | 4,820,964.50 | 3,283,881.75 |
| RMSE | 2,195.67 | 1,812.15 |
| R² Score | 0.7764 | 0.8477 |

## Installation

```bash
git clone YOUR_REPOSITORY_URL
cd Flight-Fare-Prediction
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

Make sure the trained model files are available in the `models/` directory before running the application.