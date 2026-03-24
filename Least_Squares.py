# least_squares--最小二乘法
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def add_bias_term(X): #添加偏置
    return np.hstack([np.ones((X.shape[0], 1)), X])

def least_squares(X, y): #最小二乘法函数
    X_bias = add_bias_term(X)
    X_T = X_bias.T
    theta = np.linalg.inv(X_T @ X_bias + 1e-8 * np.eye(2)) @ X_T @ y #1e-8
    return theta

def predict(X, theta): #预测函数
    X_bias = add_bias_term(X)
    return X_bias @ theta

def calculate_mse(y_true, y_pred): #计算均方误差
    return np.mean((y_true - y_pred) ** 2)


def plot_least_squares(X_train, y_train, X_test, y_test, theta): #可视化函数

    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 14
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12

    plt.figure(figsize=(10, 6))

    b, a = theta[0], theta[1]
    fit_line_label = f'$y = {a:.4f}x + {b:.4f}$'

    plt.scatter(X_train, y_train, color="#1070b0", alpha=0.8, s=60, label='Training Data', zorder=2)
    plt.scatter(X_test, y_test, color="#24b05e", alpha=0.8, s=60, label='Test Data', zorder=2, marker='s')


    x_line = np.linspace(min(X_train.min(), X_test.min()) - 0.1,
                         max(X_train.max(), X_test.max()) + 0.1, 100).reshape(-1, 1)
    y_line = predict(x_line, theta)
    plt.plot(x_line, y_line, color='#e74c3c', linewidth=2.5, label=fit_line_label, zorder=3)


    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.title('Linear Fitting Result by Least Squares Method')
    plt.legend(frameon=False)
    plt.grid(True, alpha=0.3, zorder=1, linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('least_squares_fitting.png', dpi=300, bbox_inches='tight', facecolor='white')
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

    # 最小二乘
    theta = least_squares(X_train, y_train)
    
    y_train_pred = predict(X_train, theta)#
    y_test_pred = predict(X_test, theta)
    
    # 误差计算
    train_mse = calculate_mse(y_train, y_train_pred)
    test_mse = calculate_mse(y_test, y_test_pred)


#结果输出
    print(f"拟合直线：y = {theta[1]:.4f}x + {theta[0]:.4f}")

    print(f"训练误差：{train_mse:.6f}")
    print(f"测试误差：{test_mse:.6f}")

    plot_least_squares(X_train, y_train, X_test, y_test, theta)
