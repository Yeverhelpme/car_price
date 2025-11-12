import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


def create_prediction_plot(y_true, y_pred):
    """创建预测值vs实际值图表"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=y_true.flatten()[:1000],
        y=y_pred[:1000],
        mode='markers',
        name='预测值',
        marker=dict(color='royalblue', opacity=0.6)
    ))

    # 添加理想预测线
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())

    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='理想预测线',
        line=dict(color='red', dash='dash')
    ))

    fig.update_layout(
        title='模型预测值 vs 实际值',
        xaxis_title='实际值（标准化后）',
        yaxis_title='预测值（标准化后）',
        showlegend=True
    )

    return fig


def create_residual_plot(y_true, y_pred):
    """创建残差图"""
    residuals = y_true.flatten() - y_pred

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=y_pred[:1000],
        y=residuals[:1000],
        mode='markers',
        marker=dict(color='orange', opacity=0.6)
    ))

    # 添加零参考线
    fig.add_hline(y=0, line_dash="dash", line_color="red")

    fig.update_layout(
        title='残差图',
        xaxis_title='预测值（标准化后）',
        yaxis_title='残差（实际值 - 预测值）'
    )

    return fig


def create_feature_importance(model, feature_names):
    """创建特征重要性图表"""
    importance_scores = model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores
    }).sort_values('importance', ascending=True)

    fig = px.bar(
        feature_importance_df.tail(10),  # 显示最重要的10个特征
        x='importance',
        y='feature',
        orientation='h',
        title='特征重要性排名'
    )

    return fig