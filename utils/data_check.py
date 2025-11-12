import pandas as pd
import numpy as np
import streamlit as st


def check_data_quality(data, features):
    """检查数据质量"""
    st.subheader("🔍 数据质量检查")

    issues = []

    # 检查特征是否存在
    missing_features = [f for f in features if f not in data.columns]
    if missing_features:
        issues.append(f"缺失特征: {missing_features}")

    # 检查缺失值
    for feature in features:
        if feature in data.columns:
            missing_count = data[feature].isnull().sum()
            if missing_count > 0:
                issues.append(f"{feature}: {missing_count} 个缺失值")

    # 检查数据类型
    for feature in features:
        if feature in data.columns:
            dtype = data[feature].dtype
            if dtype not in ['int64', 'float64']:
                issues.append(f"{feature}: 非数值类型 {dtype}")

    # 显示问题
    if issues:
        st.warning("发现以下数据问题:")
        for issue in issues:
            st.write(f"- {issue}")

        # 提供修复建议
        if st.button("自动修复数据问题"):
            return fix_data_issues(data, features, issues)
    else:
        st.success("✅ 数据质量良好")

    return data


def fix_data_issues(data, features, issues):
    """修复数据问题"""
    st.write("正在修复数据问题...")

    data_fixed = data.copy()

    for feature in features:
        if feature in data_fixed.columns:
            # 处理缺失值
            if data_fixed[feature].isnull().sum() > 0:
                if data_fixed[feature].dtype in ['int64', 'float64']:
                    # 数值特征用中位数填充
                    median_val = data_fixed[feature].median()
                    data_fixed[feature].fillna(median_val, inplace=True)
                    st.write(f"- {feature}: 用中位数 {median_val} 填充缺失值")
                else:
                    # 分类特征用众数填充
                    mode_val = data_fixed[feature].mode()[0] if len(data_fixed[feature].mode()) > 0 else 0
                    data_fixed[feature].fillna(mode_val, inplace=True)
                    st.write(f"- {feature}: 用众数 {mode_val} 填充缺失值")

            # 确保数值类型
            if data_fixed[feature].dtype not in ['int64', 'float64']:
                try:
                    data_fixed[feature] = pd.to_numeric(data_fixed[feature], errors='coerce')
                    # 再次检查缺失值
                    if data_fixed[feature].isnull().sum() > 0:
                        data_fixed[feature].fillna(0, inplace=True)
                    st.write(f"- {feature}: 转换为数值类型")
                except:
                    st.warning(f"- {feature}: 无法转换为数值类型，可能需要手动处理")

    st.success("✅ 数据修复完成")
    return data_fixed