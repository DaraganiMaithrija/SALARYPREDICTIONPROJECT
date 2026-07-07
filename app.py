import streamlit as st
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -----------------------------
# Create Dataset (in code itself)
# -----------------------------
data = pd.DataFrame({
    "YearsExperience": [1,2,3,4,5,6,7,8,9,10],
    "Salary": [30000,35000,40000,45000,50000,60000,65000,70000,80000,90000]
})

# -----------------------------
# Train Model
# -----------------------------
X = data[["YearsExperience"]]
y = data["Salary"]

model = LinearRegression()
model.fit(X, y)

# -----------------------------stream
# Streamlit UI
# -----------------------------
st.title("💼 Salary Prediction App")
st.write("Enter your experience to predict salary")

# Input
experience = st.number_input("Years of Experience", min_value=0.0, max_value=50.0, step=0.5)

# Prediction
if st.button("Predict Salary"):
    exp_array = np.array([[experience]])
    prediction = model.predict(exp_array)

    st.success(f"💰 Predicted Salary: ₹ {int(prediction[0])}")

# -----------------------------
# Graph Section
# -----------------------------
st.subheader("📊 Salary vs Experience Graph")

plt.clf()

# Scatter plot (actual data)
plt.scatter(data["YearsExperience"], data["Salary"], label="Actual Data")

# Regression line
X_range = np.linspace(data["YearsExperience"].min(), data["YearsExperience"].max(), 100).reshape(-1, 1)
y_pred_line = model.predict(X_range)

plt.plot(X_range, y_pred_line, label="Regression Line")

# Highlight user point
if experience > 0:
    user_salary = model.predict([[experience]])
    plt.scatter(experience, user_salary, s=100, label="Your Prediction")

# Labels
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction using Linear Regression")
plt.legend()

# Show graph
st.pyplot(plt)