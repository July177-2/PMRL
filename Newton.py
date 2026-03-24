# newton_method--牛顿法
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12


def add_bias_term(X):
    return np.hstack([np.ones((X.shape[0], 1)), X])


def calculate_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def newton_method(X, y, epochs=100, tol=1e-8): #牛顿法

    X_bias = add_bias_term(X)
    n_samples, n_features = X_bias.shape
    theta = np.array([0.0, 0.0])
    X_T = X_bias.T

    for epoch in range(epochs):
        y_pred = X_bias @ theta
        residual = y_pred - y
        gradient = (2 / n_samples) * X_T @ residual

        hessian = (2 / n_samples) * X_T @ X_bias
        try:
            hessian_inv = np.linalg.inv(hessian)
        except np.linalg.LinAlgError:
            hessian += 1e-6 * np.eye(n_features)
            hessian_inv = np.linalg.inv(hessian)

        theta_new = theta - hessian_inv @ gradient

        if np.linalg.norm(theta_new - theta) < tol:
            print(f"提前收敛，迭代次数：{epoch+1}")
            break

        theta = theta_new

    return theta


def predict(X, theta):
    X_bias = add_bias_term(X)
    return X_bias @ theta


def plot_fitting_result(X_train, y_train, X_test, y_test, theta):#绘图
    plt.figure(figsize=(10, 6))

    b, a = theta[0], theta[1]
    fit_label = f'$y = {a:.4f}x + {b:.4f}$'

    plt.scatter(X_train, y_train, color="#1070b0", alpha=0.8, s=60, label='Training Data', zorder=2)
    plt.scatter(X_test, y_test, color="#24b05e", alpha=0.8, s=60, label='Test Data', zorder=2, marker='s')

    x_line = np.linspace(
        min(X_train.min(), X_test.min()) - 0.1,
        max(X_train.max(), X_test.max()) + 0.1,
        100
    ).reshape(-1, 1)
    y_line = predict(x_line, theta)
    plt.plot(x_line, y_line, color='#e74c3c', linewidth=2.5, label=fit_label, zorder=3)

    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Linear Fitting Result')
    plt.legend(frameon=False)
    plt.grid(True, alpha=0.3, zorder=1, linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('newton_fitting.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

#
if __name__ == "__main__":
    # 加载数据
    train_data = pd.read_excel("Data4Regression.xlsx", sheet_name=0)
    test_data = pd.read_excel("Data4Regression.xlsx", sheet_name=1)

    # 数据预处理
    X_train = train_data['x'].values.reshape(-1, 1)
    y_train = train_data['y_complex'].values
    X_test = test_data['x_new'].values.reshape(-1, 1)
    y_test = test_data['y_new_complex'].values

    # 牛顿法
    theta_newton = newton_method(X_train, y_train)

    # 误差计算
    y_train_pred = predict(X_train, theta_newton)
    y_test_pred = predict(X_test, theta_newton)
    train_mse = calculate_mse(y_train, y_train_pred)
    test_mse = calculate_mse(y_test, y_test_pred)

    # 结果输出
    print(f"拟合直线：y = {theta_newton[1]:.4f}x + {theta_newton[0]:.4f}")
    print(f"训练误差：{train_mse:.6f}")
    print(f"测试误差：{test_mse:.6f}")

    plot_fitting_result(X_train, y_train, X_test, y_test, theta_newton)
