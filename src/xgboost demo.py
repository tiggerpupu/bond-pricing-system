from xgboost import XGBRegressor

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

X = np.random.randn(100, 5)
y = np.random.randn(100)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
xgb_model = XGBRegressor(
    max_depth=5, learning_rate=0.1, n_estimators=100, random_state=42
)

xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f'r2 = {r2:.4f}')
print(f'mse = {mse:.4f}')


xgb_model.feature_importances_
