# rbf_nonlinear_fit--RBF 拟合
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RBFInterpolator
from sklearn.metrics import mean_squared_error

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

# data
def load_data():
    train_data = pd.read_excel("Data4Regression.xlsx", sheet_name=0)
    test_data = pd.read_excel("Data4Regression.xlsx", sheet_name=1)
    return (train_data['x'].values.reshape(-1, 1), train_data['y_complex'].values,
            test_data['x_new'].values.reshape(-1, 1), test_data['y_new_complex'].values)


X_train, y_train, X_test, y_test = load_data()

# RBF 拟合---------------------

#调参--
rbf = RBFInterpolator(
    X_train, y_train,
    neighbors=80,       # 增大，可降低局部噪声影响
    epsilon=2.0,        # 增大核宽度，曲线更平滑
    smoothing=0.01,     # 增强平滑，抑制高频抖动
    kernel='gaussian'   # 高斯核，平滑效果好
)

# 误差
y_train_pred = rbf(X_train)
y_test_pred = rbf(X_test)

train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

print(f"训练误差: {train_mse:.6f}")
print(f"测试误差: {test_mse:.6f}")
print(f"训练/测试误差差: {abs(train_mse - test_mse):.6f}") #越小泛化越好

# 
def plot_rbf_fit():
    x_smooth = np.linspace(X_train.min()-0.5, X_train.max()+0.5, 1000).reshape(-1,1)
    y_smooth = rbf(x_smooth)

    plt.figure(figsize=(14, 9))
    plt.scatter(X_train, y_train, color='#ff7f7f', alpha=0.7, s=60, label='Training Data', zorder=2)
    plt.scatter(X_test, y_test, color='#4b9cdb', alpha=0.7, s=60, label='Test Data', zorder=2)
    plt.plot(x_smooth, y_smooth, color='#2ecc71', linewidth=3, label='RBF Fit', zorder=3)

    plt.xlabel('x', fontsize=12)
    plt.ylabel('y', fontsize=12)
    plt.title('Non-linear Fit using Radial Basis Functions', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.ylim(-2.1, 2.1)
    plt.tight_layout()
    plt.savefig('rbf_fit.png', dpi=300, facecolor='white')
    plt.close()

plot_rbf_fit()
