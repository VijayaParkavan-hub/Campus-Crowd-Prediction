import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
np.random.seed(42)
n = 500
locations = ["Canteen", "Library", "Lab", "Classroom", "Playground", "Hostel"]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

data = pd.DataFrame({
    "Day": np.random.choice(days, n),
    "Hour": np.random.randint(8, 20, n),
    "Location": np.random.choice(locations, n),
    "Temperature": np.round(np.random.uniform(20, 38, n), 1),
    "Is_Holiday": np.random.choice([0, 1], n, p=[0.85, 0.15]),
    "Is_Exam_Week": np.random.choice([0, 1], n, p=[0.75, 0.25]),
    "Event_On_Campus": np.random.choice([0, 1], n, p=[0.80, 0.20]),
})

base = {
    "Canteen": 120,
    "Library": 80,
    "Lab": 60,
    "Classroom": 150,
    "Playground": 50,
    "Hostel": 90
}

data["Crowd_Count"] = (
    data["Location"].map(base)
    + np.where(data["Hour"].between(12, 14), 40, 0)
    + np.where(data["Hour"].between(8, 10), 30, 0)
    + np.where(data["Is_Exam_Week"] == 1, 25, 0)
    + np.where(data["Event_On_Campus"] == 1, 35, 0)
    - np.where(data["Is_Holiday"] == 1, 50, 0)
    + np.random.randint(-15, 15, n)
).clip(0)

file_path = "campus_crowd_data.csv"
data.to_csv(file_path, index=False)
print("Dataset saved to:", file_path)

data = pd.read_csv(file_path)

print("\n===== Dataset Overview =====")
print(data.head())

print("\n===== Dataset Info =====")
print(data.info())

print("\n===== Basic Statistics =====")
print(data.describe())

crowd = data["Crowd_Count"].to_numpy()

print("\n===== Crowd Statistics =====")
print("Average Crowd:", np.mean(crowd))
print("Max Crowd:", np.max(crowd))
print("Min Crowd:", np.min(crowd))
print("Std Dev:", np.std(crowd))

peak_idx = np.argmax(crowd)
low_idx = np.argmin(crowd)

print("\nPeak Record:", data.iloc[peak_idx].to_dict())
print("Lowest Record:", data.iloc[low_idx].to_dict())

overcrowd_rate = np.mean(crowd > 150)
print("\nOvercrowding Rate (>150):", overcrowd_rate * 100, "%")

print("\n===== Avg Crowd by Location =====")
avg_by_loc = data.groupby("Location")["Crowd_Count"].mean()
print(avg_by_loc)

print("\n===== Avg Crowd by Hour =====")
avg_by_hour = data.groupby("Hour")["Crowd_Count"].mean()
print(avg_by_hour)

num_cols = ["Hour", "Temperature", "Is_Holiday", "Is_Exam_Week", "Event_On_Campus", "Crowd_Count"]
corr_matrix = data[num_cols].corr()

print("\n===== Correlation Matrix =====")
print(corr_matrix)

data_enc = pd.get_dummies(data, columns=["Day", "Location"])

X = data_enc.drop("Crowd_Count", axis=1)
y = data_enc["Crowd_Count"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n===== Model Performance =====")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(8)

print("\n===== Feature Importance =====")
print(feat_imp)

sample = X_test.iloc[0:1]
prediction = model.predict(sample)
print("\nSample Prediction:", prediction)
joblib.dump(model, "crowd_model.pkl")
print("\nModel saved as crowd_model.pkl")

plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# Bar Plot
avg_by_loc.plot(kind="bar")
plt.title("Average Crowd by Location")
plt.show()

# Line Plot
plt.plot(avg_by_hour.index, avg_by_hour.values, marker='o')
plt.title("Crowd by Hour")
plt.show()

# Histogram
plt.hist(crowd, bins=20)
plt.title("Crowd Distribution")
plt.show()

# Actual vs Predicted
plt.scatter(y_test, y_pred)
plt.title("Actual vs Predicted")
plt.show()

# Feature Importance
feat_imp.plot(kind="barh")
plt.title("Feature Importance")
plt.show()

print("\n===== Project Completed Successfully =====")