import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder


def create_new_features(data):
    """创建新特征"""
    st.write("🎯 创建新特征...")

    # 汽车使用年限
    data['car_age'] = data['creatDate_year'] - data['regDate_year']
    st.write(f"- 创建车龄特征: creatDate_year - regDate_year")

    # 区域等级分箱
    region_price_mean = data.groupby('regionCode')['price'].mean()
    region_price_bins = pd.qcut(region_price_mean, q=5, labels=False)
    region_to_level = region_price_bins.to_dict()
    data['regionCode_level'] = data['regionCode'].map(region_to_level)
    st.write("- 创建区域等级特征")

    return data, region_to_level


def encode_categorical_features(data):
    """编码分类特征"""
    st.write("🔢 编码分类特征...")

    # 标签编码
    scaler = LabelEncoder()
    data['notRepairedDamage'] = scaler.fit_transform(data['notRepairedDamage'])
    st.write("- 完成 notRepairedDamage 标签编码")

    return data, scaler


def get_feature_lists():
    """定义特征列表"""
    continuous_features = ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3',
                           'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12',
                           'v_13', 'v_14']

    categorical_features = ['model', 'brand', 'bodyType', 'fuelType',
                            'gearbox', 'kilometer', 'notRepairedDamage', 'regionCode',
                            'seller', 'offerType']

    return continuous_features, categorical_features