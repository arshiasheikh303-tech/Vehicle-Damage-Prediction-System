# Vehicle Damage Prediction System

A machine learning system that predicts vehicle **damage severity** (Minor / Moderate / Severe)
and **estimated repair cost** from accident/vehicle features, built with scikit-learn.

## Project Structure

```
vehicle_damage_prediction/
├── data/
│   ├── vehicle_damage_dataset.csv   # 3,000-row synthetic dataset
│   └── generate_dataset.py          # script used to generate the dataset
├── models/
│   ├── damage_severity_classifier.joblib
│   ├── repair_cost_regressor.joblib
│   └── severity_label_encoder.joblib
├── notebooks/
│   └── vehicle_damage_prediction.ipynb   # full pipeline, already executed with outputs
├── requirements.txt
└── README.md
```

## Dataset

The dataset is synthetic but built with realistic relationships between features and targets
(e.g. higher impact speed, older vehicles, rollovers, and bad weather/road conditions all push
damage severity and repair cost upward). Columns:

| Column | Description |
|---|---|
| Vehicle_Type | Sedan, SUV, Hatchback, Truck, Van, Sports Car |
| Vehicle_Age_Years | Age of the vehicle in years |
| Mileage | Odometer reading |
| Collision_Type | Front, Rear, Side, Rollover, Multi-Vehicle |
| Speed_At_Impact_kmh | Estimated speed at moment of impact |
| Weather_Condition | Clear, Rain, Fog, Snow, Storm |
| Road_Condition | Dry, Wet, Icy, Under Construction, Potholed |
| Num_Passengers | Number of occupants |
| Airbag_Deployed | 1/0 |
| Seatbelt_Worn | 1/0 |
| Driver_Age | Age of the driver |
| Prior_Accidents | Number of prior accidents on record |
| **Damage_Severity** | Target (classification): Minor / Moderate / Severe |
| **Estimated_Repair_Cost** | Target (regression): repair cost in USD |

To regenerate the dataset with a different random seed or size, edit and re-run
`data/generate_dataset.py`.

## Notebook

Open `notebooks/vehicle_damage_prediction.ipynb`. It's already been executed end-to-end so
you can read the outputs directly, or re-run it yourself. It covers:

1. Data loading & exploration (EDA, class balance, correlations)
2. Preprocessing (imputation, one-hot encoding, scaling) via an sklearn `ColumnTransformer`
3. Training & comparing 3 classifiers (Logistic Regression, Random Forest, Gradient Boosting)
   for damage severity
4. Evaluation (accuracy, classification report, confusion matrix)
5. Feature importance analysis
6. Training a Random Forest Regressor for repair cost (MAE, RMSE, R²)
7. Saving both trained pipelines with `joblib`
8. A `predict_vehicle_damage()` helper function for scoring new records

## Setup

```bash
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/vehicle_damage_prediction.ipynb
```

## Using the saved models directly

```python
import joblib
import pandas as pd

clf = joblib.load("models/damage_severity_classifier.joblib")
reg = joblib.load("models/repair_cost_regressor.joblib")
le = joblib.load("models/severity_label_encoder.joblib")

record = pd.DataFrame([{
    "Vehicle_Type": "SUV",
    "Vehicle_Age_Years": 5,
    "Mileage": 60000,
    "Collision_Type": "Front",
    "Speed_At_Impact_kmh": 45,
    "Weather_Condition": "Rain",
    "Road_Condition": "Wet",
    "Num_Passengers": 2,
    "Airbag_Deployed": 1,
    "Seatbelt_Worn": 1,
    "Driver_Age": 34,
    "Prior_Accidents": 1,
}])

severity = le.inverse_transform(clf.predict(record))[0]
cost = reg.predict(record)[0]
print(severity, round(cost, 2))
```

## Extending this project

- Swap in a real accident/claims dataset in place of the synthetic one (keep the same column names, or update `feature_cols` in the notebook).
- Try `XGBoost` / `LightGBM` for potentially better accuracy.
- Wrap `predict_vehicle_damage()` in a FastAPI endpoint or Streamlit app for an interactive demo.
- Add hyperparameter tuning with `GridSearchCV`.
