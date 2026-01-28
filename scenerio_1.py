print("JAMUNA VP_24BAD038")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score

# Load datasets (corrected file paths)
bottle = pd.read_csv(r"C:\Users\jamvp\Downloads\archive (6)\bottle.csv", low_memory=False)
cast = pd.read_csv(r"C:\Users\jamvp\Downloads\archive (6)\cast.csv", low_memory=False)

# Merge to get Latitude and Longitude
data = bottle.merge(cast[['Cst_Cnt','Lat_Dec','Lon_Dec']], on='Cst_Cnt')

# Select features and target
features = ['Depthm', 'Salnty', 'O2ml_L', 'Lat_Dec', 'Lon_Dec']
target = 'T_degC'

X = data[features]
y = data[target]

# Handle missing values
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)
y = y.fillna(y.mean())

# Feature Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- Linear Regression Performance ---")
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Visualization
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")
plt.title("Actual vs Predicted Temperature")
plt.show()

plt.figure()
plt.scatter(y_pred, y_test - y_pred)
plt.axhline(0)
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

# Regularization
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.01)

ridge.fit(X_train, y_train)
lasso.fit(X_train, y_train)

print("\nRegularization Performance")
print("Ridge R2 Score:", r2_score(y_test, ridge.predict(X_test)))
print("Lasso R2 Score:", r2_score(y_test, lasso.predict(X_test)))
