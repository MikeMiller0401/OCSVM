import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm

# =====================
# 1. 生成时间序列数据
# =====================
np.random.seed(42)

# 训练数据（正常振动）
n_train = 800  # 时间步数
X_train = np.random.normal(loc=1.0, scale=0.05, size=(n_train, 1))  # 一维特征

# 测试数据
n_test_normal = 200
n_test_anomaly = 40

# 正常振动
X_test_normal = np.random.normal(loc=1.0, scale=0.05, size=(n_test_normal, 1))
# 异常振动（故障）
X_test_anomaly = np.random.normal(loc=3.5, scale=0.1, size=(n_test_anomaly, 1))

X_test = np.vstack([X_test_normal, X_test_anomaly])
y_true = np.array([1]*n_test_normal + [-1]*n_test_anomaly)  # 真实标签

# 打乱测试数据顺序
shuffle_idx = np.random.permutation(len(X_test))
X_test = X_test[shuffle_idx]
y_true = y_true[shuffle_idx]

# =====================
# 2. OC-SVM 训练与预测
# =====================
model = svm.OneClassSVM(kernel='rbf', gamma=0.1, nu=0.05)
model.fit(X_train)
y_pred = model.predict(X_test)

# =====================
# 3. 计算准确率和异常检测率
# =====================
accuracy = np.mean(y_pred == y_true)
anomaly_detection_rate = np.sum((y_pred == -1) & (y_true == -1)) / np.sum(y_true == -1)

print(f"整体准确率: {accuracy:.2%}")
print(f"异常检测率（召回率）: {anomaly_detection_rate:.2%}")

# =====================
# 4. 可视化时间序列
# =====================
plt.figure(figsize=(12, 4))
plt.plot(X_test, label='Sensor Reading', color='gray', marker='o', linestyle='-', markersize=4)
plt.scatter(np.where(y_pred==-1), X_test[y_pred==-1], color='red', label='Detected Anomaly', zorder=5)
plt.axhline(y=1.0, color='blue', linestyle='--', label='Normal Level')
plt.title("OC-SVM Anomaly Detection on 1D Time Series")
plt.xlabel("Time Step")
plt.ylabel("Vibration Value")
plt.legend()
plt.show()
