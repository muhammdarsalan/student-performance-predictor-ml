# Student Performance Predictor

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    "StudyHours": [2, 3, 5, 1, 4, 6, 7, 8, 2, 5],
    "SleepHours": [6, 7, 5, 8, 6, 5, 7, 6, 8, 7],
    "Attendance": [70, 80, 90, 60, 85, 95, 100, 90, 75, 88],
    "Score": [50, 60, 75, 40, 70, 85, 90, 88, 55, 78]
}

df = pd.DataFrame(data)

# Features & target
X = df[["StudyHours", "SleepHours", "Attendance"]]
y = df["Score"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

print("Predictions:", predictions)

# Test custom input
student = np.array([[5, 7, 85]])
predicted_score = model.predict(student)

print("Predicted Score:", predicted_score[0])

# Visualization
plt.scatter(df["StudyHours"], df["Score"])
plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.title("Study Hours vs Score")
plt.show()
