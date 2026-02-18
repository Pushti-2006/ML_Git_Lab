import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

df = pd.read_csv('dataset.csv')
print("Dataset Preview:")
print(df.head())
print("\nDataset Shape:", df.shape)

X = df[['sqft', 'bedrooms', 'age']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n" + "="*40)
print("Model Performance Metrics")
print("="*40)
print(f"R² Score: {r2:.4f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"\nFeature Importances:")
print(f"  Sqft: {model.feature_importances_[0]:.4f}")
print(f"  Bedrooms: {model.feature_importances_[1]:.4f}")
print(f"  Age: {model.feature_importances_[2]:.4f}")

print("\nPredictions vs Actual:")
for actual, predicted in zip(y_test.values, y_pred):
    print(f"  Actual: ${actual:,.0f} | Predicted: ${predicted:,.0f} | Difference: ${abs(actual-predicted):,.0f}")
