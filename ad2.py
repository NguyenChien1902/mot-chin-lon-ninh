import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

y_true = np.array([3, -0.5, 2, 7])
y_pred = np.array([2.5, 0, 2, 8])

error = y_pred - y_true
print("Sai số e = y_hat - y:", error)

mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mse)

print(f"\nKết quả:")
print(f"MSE  = {mse}")
print(f"MAE  = {mae}")
print(f"RMSE = {rmse}")
