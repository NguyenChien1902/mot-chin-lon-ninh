import numpy as np
from sklearn.metrics import accuracy_score

X = np.array([[1, 1], [2, 2], [3, 0], [0, 2], [1, 3], [2, 0]])
y_true = np.array([0, 1, 1, 0, 0, 1])

# Tính z = -3 + x1 + x2
z = -3 + X[:, 0] + X[:, 1]
print("Giá trị z cho từng mẫu:", z)

# Tính y_hat (Quy tắc: nếu z >= 0 thì y_hat = 1, ngược lại y_hat = 0)
y_pred = (z >= 0).astype(int)
print("Dự đoán y_hat:", y_pred)
print("Thực tế y:    ", y_true)

accuracy = accuracy_score(y_true, y_pred)
# Mất mát 0-1 trung bình chính là tỷ lệ lỗi (1 - accuracy)
loss_01 = 1 - accuracy

print(f"\nKết quả đánh giá:")
print(f"Độ chính xác (Accuracy): {accuracy:.2f} ({accuracy*100:.0f}%)")
print(f"Mất mát 0-1 trung bình : {loss_01:.2f}")
