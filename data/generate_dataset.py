

import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000

vehicle_types = ["Sedan", "SUV", "Hatchback", "Truck", "Van", "Sports Car"]
collision_types = ["Front", "Rear", "Side", "Rollover", "Multi-Vehicle"]
weather_conditions = ["Clear", "Rain", "Fog", "Snow", "Storm"]
road_conditions = ["Dry", "Wet", "Icy", "Under Construction", "Potholed"]

vehicle_type = np.random.choice(vehicle_types, N, p=[0.28, 0.22, 0.18, 0.12, 0.1, 0.1])
collision_type = np.random.choice(collision_types, N, p=[0.35, 0.2, 0.25, 0.05, 0.15])
weather = np.random.choice(weather_conditions, N, p=[0.5, 0.2, 0.1, 0.12, 0.08])
road_condition = np.random.choice(road_conditions, N, p=[0.5, 0.22, 0.08, 0.1, 0.1])

vehicle_age = np.random.randint(0, 20, N)
mileage = (vehicle_age * np.random.uniform(8000, 15000, N) + np.random.normal(0, 5000, N)).clip(0)
speed_at_impact = np.random.gamma(shape=3.0, scale=15, size=N).clip(0, 140)
num_passengers = np.random.randint(1, 6, N)
airbag_deployed = (speed_at_impact > np.random.uniform(25, 45, N)).astype(int)
seatbelt_worn = np.random.choice([1, 0], N, p=[0.9, 0.1])
driver_age = np.random.randint(18, 75, N)
prior_accidents = np.random.poisson(0.6, N).clip(0, 6)

# --- Build a latent "damage score" driven by physically sensible factors ---
collision_severity_map = {"Front": 1.3, "Rear": 0.8, "Side": 1.1, "Rollover": 1.9, "Multi-Vehicle": 1.6}
weather_risk_map = {"Clear": 1.0, "Rain": 1.15, "Fog": 1.25, "Snow": 1.3, "Storm": 1.4}
road_risk_map = {"Dry": 1.0, "Wet": 1.15, "Icy": 1.35, "Under Construction": 1.2, "Potholed": 1.15}
vehicle_type_resilience = {"Sedan": 1.0, "SUV": 0.9, "Hatchback": 1.05, "Truck": 0.85, "Van": 0.95, "Sports Car": 1.15}

damage_score = (
    speed_at_impact * 0.6
    + vehicle_age * 1.2
    + np.array([collision_severity_map[c] for c in collision_type]) * 20
    + np.array([weather_risk_map[w] for w in weather]) * 8
    + np.array([road_risk_map[r] for r in road_condition]) * 8
    + np.array([vehicle_type_resilience[v] for v in vehicle_type]) * 10
    + prior_accidents * 2
    + np.random.normal(0, 12, N)
)
damage_score = damage_score.clip(0)

# Damage severity classes based on quantiles of the damage score, so classes
# are reasonably balanced while still reflecting the underlying severity ranking
q1, q2 = np.quantile(damage_score, [0.35, 0.75])
severity = pd.cut(
    damage_score,
    bins=[-np.inf, q1, q2, np.inf],
    labels=["Minor", "Moderate", "Severe"],
)

# Estimated repair cost: correlated with damage score + vehicle type base cost + noise
base_cost_map = {"Sedan": 1800, "SUV": 2400, "Hatchback": 1500, "Truck": 2600, "Van": 2200, "Sports Car": 3500}
repair_cost = (
    np.array([base_cost_map[v] for v in vehicle_type])
    + damage_score * 45
    + np.random.normal(0, 500, N)
).clip(200)

df = pd.DataFrame({
    "Vehicle_Type": vehicle_type,
    "Vehicle_Age_Years": vehicle_age,
    "Mileage": mileage.round(0).astype(int),
    "Collision_Type": collision_type,
    "Speed_At_Impact_kmh": speed_at_impact.round(1),
    "Weather_Condition": weather,
    "Road_Condition": road_condition,
    "Num_Passengers": num_passengers,
    "Airbag_Deployed": airbag_deployed,
    "Seatbelt_Worn": seatbelt_worn,
    "Driver_Age": driver_age,
    "Prior_Accidents": prior_accidents,
    "Damage_Severity": severity.astype(str),
    "Estimated_Repair_Cost": repair_cost.round(2),
})

# Introduce a small amount of realistic missingness
for col in ["Mileage", "Driver_Age"]:
    mask = np.random.rand(N) < 0.02
    df.loc[mask, col] = np.nan

out_path = "/home/claude/vehicle_damage_prediction/data/vehicle_damage_dataset.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path}")
print(df["Damage_Severity"].value_counts())
print(df.head())
