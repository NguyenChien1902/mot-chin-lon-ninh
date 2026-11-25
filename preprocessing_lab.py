import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# 1. Khởi tạo dữ liệu ban đầu
train_data = {
    'Tập': ['Train 1', 'Train 2', 'Train 3', 'Train 4'],
    'Diện tích (m2)': [50.0, 70.0, np.nan, 90.0], # np.nan đại diện cho giá trị thiếu
    'Quận': ['A', 'B', 'A', 'C']
}
test_data = {
    'Tập': ['Test'],
    'Diện tích (m2)': [60.0],
    'Quận': ['B']
}

df_train = pd.DataFrame(train_data)
df_test = pd.DataFrame(test_data)

print("--- Dữ liệu ban đầu ---")
print(df_train)
print(df_test)

# ---------------------------------------------------------
# a) Điền khuyết bằng trung vị (Median Imputation)
# ---------------------------------------------------------
imputer = SimpleImputer(strategy='median')
# Tính trung vị trên tập train và điền vào chỗ thiếu
df_train[['Diện tích (m2)']] = imputer.fit_transform(df_train[['Diện tích (m2)']])

print("\n--- a) Sau khi điền khuyết ---")
print(df_train[['Tập', 'Diện tích (m2)']])

# ---------------------------------------------------------
# b) Chuẩn hóa Min-Max (Dựa trên thống kê của train)
# ---------------------------------------------------------
scaler = MinMaxScaler()
# Tìm min, max trên train và transform train
df_train[['Diện tích (m2)']] = scaler.fit_transform(df_train[['Diện tích (m2)']])
# Transform test dựa vào min, max của train
df_test[['Diện tích (m2)']] = scaler.transform(df_test[['Diện tích (m2)']])

print("\n--- b) Sau khi chuẩn hóa Min-Max ---")
print("Cột diện tích tập Train:\n", df_train['Diện tích (m2)'].values)
print("Cột diện tích tập Test:\n", df_test['Diện tích (m2)'].values)

# ---------------------------------------------------------
# c) Mã hóa One-hot cho cột Quận (Thứ tự A, B, C)
# ---------------------------------------------------------
# Chỉ định rõ categories=['A', 'B', 'C'] để đảm bảo thứ tự cột
encoder = OneHotEncoder(sparse_output=False, categories=[['A', 'B', 'C']])

# Transform cột Quận
encoded_train_quan = encoder.fit_transform(df_train[['Quận']])
encoded_test_quan = encoder.transform(df_test[['Quận']])

# Ghép cột Diện tích và các cột One-hot lại thành ma trận đặc trưng
X_train = np.hstack((df_train[['Diện tích (m2)']].values, encoded_train_quan))
X_test = np.hstack((df_test[['Diện tích (m2)']].values, encoded_test_quan))

print("\n--- c) KẾT QUẢ CUỐI CÙNG ---")
print("Ma trận đặc trưng của tập Train:")
print(X_train)

print("\nVector đặc trưng của mẫu Test:")
print(X_test)
