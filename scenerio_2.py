print("Jamuna VP 24BAD0380")

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.inspection import permutation_importance

# 2. Load dataset
df = pd.read_csv(r"C:\Users\jamvp\Downloads\archive (7)\LICI - Daily data.csv")

# Optional: Check columns
print("Columns in dataset:", df.columns)

# 3. Create target variable: 1 if Close > Open else 0
df['Price_Movement'] = np.where(df['Close'] > df['Open'], 1, 0)

# 4. Drop missing values
df.dropna(inplace=True)

# 5. Select features (no Volume column in this dataset)
X = df[['Open', 'High', 'Low']]
y = df['Price_Movement']

# 6. Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 8. Train Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# 9. Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 10. Evaluation metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 11. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})', color='blue')
plt.plot([0,1], [0,1], linestyle='--', color='red')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - LIC Stock Price Movement')
plt.legend()
plt.show()

# 12. Feature Importance
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
importance = result.importances_mean

plt.figure(figsize=(6,4))
plt.bar(['Open', 'High', 'Low'], importance, color='skyblue')
plt.title("Feature Importance")
plt.show()

# 13. Hyperparameter Tuning
param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l2'],
    'solver': ['liblinear']
}

grid = GridSearchCV(LogisticRegression(), param_grid, cv=5)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

# 14. Optimized Model
best_model = grid.best_estimator_
best_model.fit(X_train, y_train)
final_pred = best_model.predict(X_test)

print("Optimized Model Accuracy:", accuracy_score(y_test, final_pred))
