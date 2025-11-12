import pandas as pd
import streamlit as st


def handle_datetime_features(data):
    """处理时间特征"""
    st.write("🔧 处理时间特征...")

    # 检查日期格式问题
    reg_date_error = pd.to_datetime(data['regDate'].astype(str), errors='coerce').isna().any()
    creat_date_error = pd.to_datetime(data['creatDate'].astype(str), errors='coerce').isna().any()

    st.write(f"- 注册日期异常: {reg_date_error}")
    st.write(f"- 创建日期异常: {creat_date_error}")

    # 提取年份
    data['creatDate'] = pd.to_datetime(data['creatDate'].astype(str))
    data['regDate_year'] = data['regDate'].apply(lambda x: int(str(x)[:4]))
    data['creatDate_year'] = data['creatDate'].dt.year

    return data


def handle_missing_values(data):
    """处理缺失值"""
    st.write("🔧 分析缺失值...")

    missing_cols = data.columns[data.isnull().any(axis=0)]
    missing_info = data[missing_cols].isnull().sum()

    st.write("缺失值统计:")
    for col, count in missing_info.items():
        st.write(f"- {col}: {count} 个缺失值")

    # 处理notRepairedDamage中的'-'
    if 'notRepairedDamage' in data.columns:
        data['notRepairedDamage'] = data['notRepairedDamage'].replace('-', '0.0')

    return data


def check_duplicates(data):
    """检查重复值"""
    st.write("🔍 检查重复值...")

    full_dup = data.duplicated().sum()
    saleid_dup = data.duplicated('SaleID').sum()
    name_dup = data.duplicated('name').sum()

    st.write(f"- 全局重复行: {full_dup}")
    st.write(f"- SaleID重复: {saleid_dup}")
    st.write(f"- 名称重复: {name_dup}")

    return data