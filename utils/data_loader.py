import pandas as pd
import streamlit as st

@st.cache_data
def load_data():
    """加载训练数据"""
    try:
        data = pd.read_csv('assets/sample_data/used_car_train_20200313.csv', sep=' ')
        return data
    except FileNotFoundError:
        st.error("数据文件未找到，请确保CSV文件在正确路径")
        return None

@st.cache_data
def load_test_data():
    """加载测试数据"""
    try:
        test_A = pd.read_csv('assets/sample_data/used_car_testA_20200313.csv', sep=' ')
        test_B = pd.read_csv('assets/sample_data/used_car_testB_20200421.csv', sep=' ')
        test_set = pd.concat([test_A, test_B], axis=0)
        return test_set
    except FileNotFoundError:
        st.error("测试数据文件未找到")
        return None

def get_data_overview(data):
    """生成数据概览信息"""
    overview = {
        'shape': data.shape,
        'columns': data.columns.tolist(),
        'missing_values': data.isnull().sum().to_dict(),
        'numeric_stats': data.describe(),
        'dtypes': data.dtypes.to_dict()
    }
    return overview