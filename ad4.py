m_total = 2000
fraud_rate = 0.08

total_fraud = int(m_total * fraud_rate)
total_normal = m_total - total_fraud

print("--- a) Chia dữ liệu phân tầng (Stratified Split 70/15/15) ---")
splits = {'Train': 0.70, 'Validation': 0.15, 'Test': 0.15}
for name, ratio in splits.items():
    m_split = int(m_total * ratio)
    fraud_split = int(total_fraud * ratio)
    normal_split = m_split - fraud_split
    print(f"{name} ({int(ratio*100)}%): Tổng = {m_split:4} | Gian lận = {fraud_split:3} | Bình thường = {normal_split:4}")

print("\n--- b) Mô hình 'luôn đoán không gian lận' trên tập Test ---")
test_total = int(m_total * 0.15)
test_fraud = int(total_fraud * 0.15)
test_normal = test_total - test_fraud

# Nếu luôn đoán không gian lận => Số dự đoán đúng bằng đúng số mẫu bình thường
accuracy = test_normal / test_total
print(f"Accuracy trên tập Test: {accuracy:.4f} (hay {accuracy*100:.0f}%)")

# Recall của lớp gian lận = TP / (TP + FN)
# Do luôn đoán không gian lận => Không phát hiện được ca gian lận nào (TP = 0)
TP = 0
FN = test_fraud
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
print(f"Recall của lớp gian lận : {recall:.4f}")

print("\n--- c) Nhận xét ---")
print("- Việc dùng Accuracy cho bài toán này là một 'cái bẫy'.")
print("- Dù mô hình đạt Accuracy rất cao (92%) nhưng Recall lại bằng 0 (hoàn toàn vô dụng trong việc phát hiện gian lận).")
print("- Kết luận: Accuracy không phù hợp để đánh giá các bộ dữ liệu mất cân bằng nghiêm trọng (imbalanced data). Nên dùng các độ đo khác như Recall, Precision, hoặc F1-score.")
