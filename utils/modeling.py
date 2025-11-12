import xgboost
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import streamlit as st
import joblib
import os
import numpy as np

def prepare_model_data(data, features):
    """准备建模数据"""
    st.write("📊 准备建模数据...")

    target = data['price']

    # 检查特征是否存在
    missing_features = [f for f in features if f not in data.columns]
    if missing_features:
        st.error(f"以下特征在数据中不存在: {missing_features}")
        return None, None, None, None, None

    # 检查缺失值
    st.write("检查数据质量...")
    st.write(f"- 特征缺失值统计:")
    for feature in features:
        missing_count = data[feature].isnull().sum()
        if missing_count > 0:
            st.warning(f"  {feature}: {missing_count} 个缺失值")

    # 检查无穷大值
    for feature in features:
        if data[feature].dtype in ['float64', 'int64']:
            inf_count = np.isinf(data[feature]).sum()
            if inf_count > 0:
                st.warning(f"  {feature}: {inf_count} 个无穷大值")

    # 划分训练测试集
    x_train, x_test, y_train, y_test = train_test_split(
        data[features], target, random_state=42, test_size=0.3
    )

    st.write(f"- 训练集大小: {x_train.shape}")
    st.write(f"- 测试集大小: {x_test.shape}")

    # 检查划分后的数据
    st.write(f"- 训练集目标变量范围: {y_train.min():.2f} ~ {y_train.max():.2f}")
    st.write(f"- 测试集目标变量范围: {y_test.min():.2f} ~ {y_test.max():.2f}")

    # 标准化目标变量
    std = StandardScaler()
    y_train_scaler = std.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaler = std.transform(y_test.values.reshape(-1, 1))

    return x_train, x_test, y_train_scaler, y_test_scaler, std


def train_xgboost_model(x_train, y_train):
    """训练XGBoost模型"""
    st.write("🤖 训练XGBoost模型...")

    # 检查输入数据
    if x_train is None or y_train is None:
        st.error("训练数据为空，无法训练模型")
        return None

    # 确保数据格式正确
    try:
        x_values = x_train.values if hasattr(x_train, 'values') else x_train
        y_values = y_train.flatten() if len(y_train.shape) > 1 else y_train

        st.write(f"- 输入特征形状: {x_values.shape}")
        st.write(f"- 目标变量形状: {y_values.shape}")

        # 检查是否有NaN或无穷大
        if np.any(np.isnan(x_values)):
            st.warning("特征数据包含NaN值，进行填充处理...")
            x_values = np.nan_to_num(x_values, nan=0.0)

        if np.any(np.isnan(y_values)):
            st.warning("目标变量包含NaN值，进行填充处理...")
            y_values = np.nan_to_num(y_values, nan=0.0)

    except Exception as e:
        st.error(f"数据预处理错误: {e}")
        return None

    # 显示模型参数
    params = {
        'n_estimators': 100,  # 先减少树的数量，加快训练
        'max_depth': 6,  # 减少深度，防止过拟合
        'learning_rate': 0.1,
        'subsample': 0.8,
        'random_state': 42
    }

    st.write("模型参数:")
    for key, value in params.items():
        st.write(f"- {key}: {value}")

    # 创建模型 - 简化版本，避免复杂参数
    try:
        model = xgboost.XGBRegressor(**params)

        # 模拟训练过程
        progress_bar = st.progress(0)
        status_text = st.empty()

        # 实际训练
        st.write("开始模型训练...")
        model.fit(x_values, y_values)

        # 更新进度条
        for i in range(100):
            progress_bar.progress(i + 1)
            if i % 20 == 0:
                status_text.text(f"训练进度: {i + 1}%")

        st.success("✅ 模型训练完成!")

        return model

    except Exception as e:
        st.error(f"模型训练失败: {e}")
        st.info("尝试使用更简单的模型参数...")

        # 备用方案：使用更简单的参数
        try:
            simple_model = xgboost.XGBRegressor(
                n_estimators=50,
                max_depth=3,
                learning_rate=0.1,
                random_state=42
            )
            simple_model.fit(x_values, y_values)
            st.success("✅ 使用简化参数训练成功!")
            return simple_model
        except Exception as e2:
            st.error(f"简化模型也失败: {e2}")
            return None

def evaluate_model(model, x_test, y_test):
    """评估模型性能"""
    st.write("📈 评估模型性能...")

    y_pred = model.predict(x_test.values)

    # 计算指标
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # 显示结果
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("平均绝对误差 (MAE)", f"{mae:.4f}")
    with col2:
        st.metric("均方误差 (MSE)", f"{mse:.4f}")
    with col3:
        st.metric("决定系数 (R²)", f"{r2:.4f}")

    return y_pred, {'mae': mae, 'mse': mse, 'r2': r2}


def save_model(model, scaler, filepath='models/car_price_model.pkl'):
    """保存模型"""
    os.makedirs('models', exist_ok=True)
    joblib.dump({'model': model, 'scaler': scaler}, filepath)
    st.success(f"💾 模型已保存到: {filepath}")