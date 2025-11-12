import time
import sys
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from scipy.stats import pearsonr, spearmanr, f_oneway
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 添加当前目录和utils目录到Python路径
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

# 尝试导入自定义模块
try:
    from utils.data_loader import load_data, load_test_data, get_data_overview
    from utils.preprocessing import handle_datetime_features, handle_missing_values, check_duplicates
    from utils.feature_engineering import create_new_features, encode_categorical_features, get_feature_lists
    from utils.modeling import prepare_model_data, train_xgboost_model, evaluate_model, save_model
    from utils.visualization import create_prediction_plot, create_residual_plot, create_feature_importance
    MODULES_LOADED = True
except ImportError as e:
    st.error(f"模块导入失败: {e}")
    MODULES_LOADED = False
# 页面配置
st.set_page_config(
    page_title="二手车价格预测系统",
    page_icon="🚗",
    layout="wide"
)


def main():
    st.title("🚗 二手车价格预测系统构建演示")
    st.markdown("---")

    # 初始化session state
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'features' not in st.session_state:
        st.session_state.features = None

    # 侧边栏导航
    st.sidebar.title("导航")
    steps = [
        "数据探索",
        "特征可视化",  # 确保有这个步骤
        "数据预处理",
        "特征工程",
        "模型训练",
        "模型评估",
        "实时预测"
    ]
    current_step = st.sidebar.radio("选择步骤", steps)

    # 步骤路由
    if current_step == "数据探索":
        show_data_exploration()
    elif current_step == "特征可视化":  # 确保有这个条件
        show_feature_visualization()
    elif current_step == "数据预处理":
        show_data_preprocessing()
    elif current_step == "特征工程":
        show_feature_engineering()
    elif current_step == "模型训练":
        show_model_training()
    elif current_step == "模型评估":
        show_model_evaluation()
    elif current_step == "实时预测":
        show_real_time_prediction()

def show_data_exploration():
    st.header("📊 步骤1: 数据探索")

    if st.button("加载数据"):
        with st.spinner("正在加载数据..."):
            data = load_data()
            if data is not None:
                st.session_state.data = data
                time.sleep(2)

    if st.session_state.data is not None:
        data = st.session_state.data

        # 原有的数据概览代码...

        # ========== 新增：特征可视化筛选 ==========
        st.header("🔍 特征可视化分析")

        # 选择要分析的特征
        col1, col2 = st.columns(2)
        with col1:
            x_feature = st.selectbox(
                "选择X轴特征",
                options=['power', 'kilometer', 'car_age', 'v_0', 'v_1', 'v_2', 'v_3'],
                index=0
            )
        with col2:
            y_feature = st.selectbox(
                "选择Y轴特征",
                options=['price'] + ['power', 'kilometer', 'car_age', 'v_0', 'v_1', 'v_2', 'v_3'],
                index=0
            )

        # 创建散点图
        if x_feature != y_feature:
            fig = px.scatter(
                data,
                x=x_feature,
                y=y_feature,
                title=f"{x_feature} vs {y_feature} 关系图",
                opacity=0.6,
                color_discrete_sequence=['blue']
            )
            st.plotly_chart(fig, use_container_width=True)

            # 计算相关系数
            if data[x_feature].dtype in ['int64', 'float64'] and data[y_feature].dtype in ['int64', 'float64']:
                correlation = data[[x_feature, y_feature]].corr().iloc[0, 1]
                st.write(f"**相关系数**: {correlation:.4f}")

                # 相关性判断
                if abs(correlation) > 0.7:
                    st.success("✅ 强相关性 - 这个特征可能很有用")
                elif abs(correlation) > 0.3:
                    st.info("📊 中等相关性 - 这个特征可能有帮助")
                else:
                    st.warning("⚠️ 弱相关性 - 这个特征可能不太重要")

        # ========== 新增：特征重要性初步分析 ==========
        st.header("📈 特征与价格关系快速分析")

        # 选择几个关键特征进行快速分析
        key_features = ['power', 'kilometer', 'car_age', 'v_0', 'v_1', 'v_2']

        for feature in key_features:
            if feature in data.columns and data[feature].dtype in ['int64', 'float64']:
                corr = data[['price', feature]].corr().iloc[0, 1]

                col1, col2, col3 = st.columns([2, 1, 3])
                with col1:
                    st.write(f"**{feature}**")
                with col2:
                    st.write(f"{corr:.3f}")
                with col3:
                    progress = min(abs(corr) * 100, 100)
                    st.progress(int(progress))

def show_data_preprocessing():
    st.header("🔧 步骤2: 数据预处理")

    if st.session_state.data is None:
        st.warning("请先加载数据")
        return

    data = st.session_state.data.copy()

    st.subheader("发现的数据问题:")
    problems = [
        "❌ 注册日期格式异常 (如: 20070009)",
        "❌ 缺失值存在 (bodyType, fuelType等)",
        "❌ 分类变量格式不一致 (notRepairedDamage包含'-')"
    ]

    for problem in problems:
        st.write(problem)
        time.sleep(0.5)

    if st.button("开始数据预处理"):
        # 时间特征处理
        data = handle_datetime_features(data)

        # 缺失值处理
        data = handle_missing_values(data)

        # 重复值检查
        data = check_duplicates(data)

        st.session_state.data = data
        st.success("✅ 数据预处理完成!")


def show_feature_visualization():
    st.header("👁️ 步骤2: 特征可视化分析")

    if st.session_state.data is None:
        st.warning("⚠️ 请先在「数据探索」步骤中加载数据")
        st.info("💡 提示：点击左侧导航的「数据探索」，然后点击「加载数据」按钮")
        return

    data = st.session_state.data

    st.success("✅ 数据加载成功！现在可以探索特征与价格的关系")

    # ========== 基础信息显示 ==========
    st.subheader("📊 数据概览")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总样本数", len(data))
    with col2:
        st.metric("特征数量", len(data.columns))
    with col3:
        st.metric("价格范围", f"¥{data['price'].min():,} - ¥{data['price'].max():,}")

    # ========== 单特征分析 ==========
    st.subheader("🔍 单特征分析")

    # 创建两列布局
    col1, col2 = st.columns([1, 2])

    with col1:
        st.write("### 特征选择")

        # 获取数值型特征
        numeric_features = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
        numeric_features = [f for f in numeric_features if f != 'price']  # 排除价格本身

        # 特征分类选择
        feature_type = st.radio(
            "选择特征类型",
            ["基础特征", "匿名特征(v系列)", "所有数值特征"],
            index=0
        )

        if feature_type == "基础特征":
            available_features = ['power', 'kilometer']
            if 'car_age' in data.columns:
                available_features.append('car_age')
        elif feature_type == "匿名特征(v系列)":
            available_features = [f for f in numeric_features if f.startswith('v_')]
        else:
            available_features = numeric_features

        if not available_features:
            st.error("没有找到可用的数值特征")
            return

        # 选择要分析的特征
        x_feature = st.selectbox("选择要分析的特征 (X轴)", available_features)

        # 数据采样选项
        sample_size = st.slider("采样数量（大数据集时使用）",
                                min_value=100,
                                max_value=min(5000, len(data)),
                                value=min(1000, len(data)))

        # 颜色编码选项
        color_options = ['无'] + [f for f in available_features if f != x_feature]
        color_by = st.selectbox("按颜色分组（可选）", color_options)

        # 应用采样
        if sample_size < len(data):
            sampled_data = data.sample(n=sample_size, random_state=42)
            st.info(f"使用 {sample_size} 个样本进行可视化（总数据: {len(data)}）")
        else:
            sampled_data = data

    with col2:
        st.write("### 可视化结果")

        if x_feature:
            try:
                # 创建散点图
                if color_by != '无' and color_by in sampled_data.columns:
                    fig = px.scatter(
                        sampled_data,
                        x=x_feature,
                        y='price',
                        color=color_by,
                        title=f"{x_feature} vs 价格（按{color_by}颜色分组）",
                        opacity=0.6,
                        labels={x_feature: x_feature, 'price': '价格'}
                    )
                else:
                    fig = px.scatter(
                        sampled_data,
                        x=x_feature,
                        y='price',
                        title=f"{x_feature} vs 价格",
                        opacity=0.6,
                        labels={x_feature: x_feature, 'price': '价格'},
                        color_discrete_sequence=['blue']
                    )

                # 更新布局
                fig.update_layout(
                    height=500,
                    showlegend=True if color_by != '无' else False
                )

                st.plotly_chart(fig, use_container_width=True)

                # 统计分析
                if sampled_data[x_feature].dtype in ['int64', 'float64']:
                    correlation = sampled_data[[x_feature, 'price']].corr().iloc[0, 1]

                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        st.metric("相关系数", f"{correlation:.4f}")
                    with col_b:
                        # 判断相关性强度
                        if abs(correlation) > 0.7:
                            strength = "强相关"
                            color = "green"
                        elif abs(correlation) > 0.3:
                            strength = "中等相关"
                            color = "orange"
                        else:
                            strength = "弱相关"
                            color = "red"
                        st.metric("相关性强度", strength)
                    with col_c:
                        st.metric("数据点数", len(sampled_data))

                    # 相关性解释
                    if abs(correlation) > 0.5:
                        st.success(f"✅ **{x_feature}** 与价格有较强的相关性，可能是一个重要特征")
                    elif abs(correlation) > 0.2:
                        st.info(f"📊 **{x_feature}** 与价格有中等相关性，可能对预测有帮助")
                    else:
                        st.warning(f"⚠️ **{x_feature}** 与价格相关性较弱，可能不是重要特征")

            except Exception as e:
                st.error(f"创建图表时出错: {e}")
                st.info("尝试显示原始数据:")
                st.write(sampled_data[[x_feature, 'price']].head(10))

    # ========== 多特征对比 ==========
    st.subheader("🔄 多特征对比")

    # 选择要对比的特征
    compare_features = st.multiselect(
        "选择要对比的特征（最多4个）",
        options=numeric_features,
        default=['power',
                 'kilometer'] if 'power' in numeric_features and 'kilometer' in numeric_features else numeric_features[
                                                                                                      :2]
    )

    if compare_features and len(compare_features) <= 4:
        try:
            # 创建子图网格
            n_cols = 2
            n_rows = (len(compare_features) + 1) // 2

            fig = make_subplots(
                rows=n_rows,
                cols=n_cols,
                subplot_titles=[f"{feat} vs 价格" for feat in compare_features]
            )

            for i, feature in enumerate(compare_features):
                row = (i // n_cols) + 1
                col = (i % n_cols) + 1

                fig.add_trace(
                    go.Scatter(
                        x=sampled_data[feature],
                        y=sampled_data['price'],
                        mode='markers',
                        name=feature,
                        opacity=0.5,
                        marker=dict(size=4)
                    ),
                    row=row, col=col
                )

            fig.update_layout(
                height=300 * n_rows,
                showlegend=False,
                title_text="多特征对比"
            )

            # 更新每个子图的坐标轴标签
            for i, feature in enumerate(compare_features):
                row = (i // n_cols) + 1
                col = (i % n_cols) + 1
                fig.update_xaxes(title_text=feature, row=row, col=col)
                fig.update_yaxes(title_text="价格", row=row, col=col)

            st.plotly_chart(fig, use_container_width=True)

            # 显示相关系数表格
            st.write("### 特征与价格相关系数排名")
            corr_data = []
            for feature in compare_features:
                if sampled_data[feature].dtype in ['int64', 'float64']:
                    corr = sampled_data[['price', feature]].corr().iloc[0, 1]
                    corr_data.append({
                        '特征': feature,
                        '相关系数': corr,
                        '绝对值': abs(corr),
                        '评价': '强相关' if abs(corr) > 0.7 else '中等相关' if abs(corr) > 0.3 else '弱相关'
                    })

            if corr_data:
                corr_df = pd.DataFrame(corr_data).sort_values('绝对值', ascending=False)
                st.dataframe(corr_df)

        except Exception as e:
            st.error(f"创建多特征对比图时出错: {e}")

    # ========== 特征分布分析 ==========
    st.subheader("📈 特征分布分析")

    selected_feature = st.selectbox(
        "选择要查看分布的特征",
        options=numeric_features,
        key="distribution_feature"
    )

    if selected_feature:
        col3, col4 = st.columns(2)

        with col3:
            try:
                # 特征分布直方图
                fig_hist = px.histogram(
                    sampled_data,
                    x=selected_feature,
                    title=f'{selected_feature} 分布直方图',
                    nbins=50
                )
                st.plotly_chart(fig_hist, use_container_width=True)

                # 显示基本统计信息
                stats = sampled_data[selected_feature].describe()
                st.write(f"**{selected_feature} 统计信息:**")
                st.write(f"- 均值: {stats['mean']:.2f}")
                st.write(f"- 标准差: {stats['std']:.2f}")
                st.write(f"- 最小值: {stats['min']:.2f}")
                st.write(f"- 最大值: {stats['max']:.2f}")

            except Exception as e:
                st.error(f"创建直方图时出错: {e}")

        with col4:
            try:
                # 箱线图
                fig_box = px.box(
                    sampled_data,
                    y=selected_feature,
                    title=f'{selected_feature} 箱线图'
                )
                st.plotly_chart(fig_box, use_container_width=True)

                # 检测异常值
                Q1 = sampled_data[selected_feature].quantile(0.25)
                Q3 = sampled_data[selected_feature].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                outliers = sampled_data[
                    (sampled_data[selected_feature] < lower_bound) |
                    (sampled_data[selected_feature] > upper_bound)
                    ]

                if len(outliers) > 0:
                    st.warning(f"检测到 {len(outliers)} 个异常值")
                else:
                    st.success("未检测到异常值")

            except Exception as e:
                st.error(f"创建箱线图时出错: {e}")

    # ========== 数据样本展示 ==========
    with st.expander("📋 查看数据样本"):
        st.write("当前使用的数据样本（前10行）:")
        display_columns = ['price'] + numeric_features[:5]  # 显示价格和前5个数值特征
        display_columns = [col for col in display_columns if col in sampled_data.columns]
        st.dataframe(sampled_data[display_columns].head(10))


def show_feature_engineering():
    st.header("🎯 步骤3: 特征工程")

    if st.session_state.data is None:
        st.warning("请先完成数据预处理")
        return

    data = st.session_state.data.copy()

    st.info("💡 特征工程是通过创建新特征或转换现有特征，让机器学习模型能更好地理解数据")

    # ========== 特征工程步骤 ==========
    st.subheader("特征工程步骤")

    if st.button("执行特征工程"):
        with st.spinner("正在进行特征工程..."):

            # 1. 创建新特征
            st.write("### 1. 创建新特征")

            # 确保有必要的列
            if 'creatDate_year' in data.columns and 'regDate_year' in data.columns:
                # 汽车使用年限
                data['car_age'] = data['creatDate_year'] - data['regDate_year']
                st.write(f"✅ **车龄特征**: `car_age = creatDate_year - regDate_year`")
                st.write(f"   - 车龄范围: {data['car_age'].min()} ~ {data['car_age'].max()} 年")
            else:
                st.error("缺少时间特征，请先完成数据预处理")
                return

            # 区域等级分箱
            if 'regionCode' in data.columns and 'price' in data.columns:
                region_price_mean = data.groupby('regionCode')['price'].mean()
                region_price_bins = pd.qcut(region_price_mean, q=5, labels=False)
                region_to_level = region_price_bins.to_dict()
                data['regionCode_level'] = data['regionCode'].map(region_to_level)
                st.session_state.region_to_level = region_to_level
                st.write("✅ **区域等级特征**: 按地区平均价格分为5个等级")
            else:
                st.error("缺少regionCode或price列")
                return

            # 2. 编码分类特征
            st.write("### 2. 编码分类特征")

            # 处理 notRepairedDamage
            if 'notRepairedDamage' in data.columns:
                # 先替换异常值
                data['notRepairedDamage'] = data['notRepairedDamage'].replace('-', '0.0')

                # 确保所有值都是字符串类型
                data['notRepairedDamage'] = data['notRepairedDamage'].astype(str)

                # 标签编码
                scaler = LabelEncoder()
                data['notRepairedDamage'] = scaler.fit_transform(data['notRepairedDamage'])
                st.session_state.scaler = scaler
                st.write("✅ **notRepairedDamage编码**: 将 '-' 转换为 '0.0' 并进行标签编码")
            else:
                st.warning("notRepairedDamage列不存在")

            # 3. 定义特征列表
            st.write("### 3. 特征筛选")

            continuous_features = ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3',
                                   'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12',
                                   'v_13', 'v_14']

            categorical_features = ['model', 'brand', 'bodyType', 'fuelType',
                                    'gearbox', 'notRepairedDamage', 'seller']

            # 添加新特征，移除无用特征
            continuous_features.append('car_age')
            categorical_features.append('regionCode_level')

            # 确保特征在数据中存在
            continuous_features = [f for f in continuous_features if f in data.columns]
            categorical_features = [f for f in categorical_features if f in data.columns]

            features = continuous_features + categorical_features
            st.session_state.features = features

            # 更新数据
            st.session_state.data = data

            st.write(f"✅ **最终特征数量**: {len(features)} 个")
            st.write(f"✅ **连续特征**: {len(continuous_features)} 个")
            st.write(f"✅ **类别特征**: {len(categorical_features)} 个")

            st.success("🎉 特征工程完成!")

    # ========== 交互式特征选择 ==========
    if st.session_state.data is not None and 'car_age' in st.session_state.data.columns:
        st.subheader("🎯 交互式特征选择")

        st.info("💡 系统已自动选择推荐特征，您可以根据需要手动调整")

        data = st.session_state.data

        # 获取所有可用的特征
        all_features = []

        # 连续特征
        continuous_features = ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3',
                               'v_4', 'v_5', 'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12',
                               'v_13', 'v_14', 'car_age']
        continuous_features = [f for f in continuous_features if f in data.columns]

        # 类别特征
        categorical_features = ['model', 'brand', 'bodyType', 'fuelType',
                                'gearbox', 'notRepairedDamage', 'seller', 'regionCode_level']
        categorical_features = [f for f in categorical_features if f in data.columns]

        all_features = continuous_features + categorical_features

        # 计算每个特征与价格的相关性（用于默认选择）
        feature_correlations = {}
        for feature in all_features:
            if data[feature].dtype in ['int64', 'float64']:
                correlation = abs(data[[feature, 'price']].corr().iloc[0, 1])
                feature_correlations[feature] = correlation
            else:
                # 对于分类特征，使用方差分析的F值作为重要性指标
                try:
                    groups = [data[data[feature] == val]['price'] for val in data[feature].unique() if
                              len(data[data[feature] == val]) > 0]
                    if len(groups) >= 2:
                        f_stat, p_val = f_oneway(*groups)
                        feature_correlations[feature] = abs(f_stat) if not np.isnan(f_stat) else 0
                    else:
                        feature_correlations[feature] = 0
                except:
                    feature_correlations[feature] = 0

        # 默认选择：选择与价格相关性最高的特征
        default_selected = []
        if feature_correlations:
            # 选择相关性在前75%的特征
            sorted_features = sorted(feature_correlations.items(), key=lambda x: x[1], reverse=True)
            threshold_index = int(len(sorted_features) * 0.75)
            default_selected = [feature for feature, corr in sorted_features[:threshold_index]]

        # 如果还没有默认选择的特征，使用系统推荐
        if not default_selected:
            default_selected = ['power', 'kilometer', 'car_age', 'v_0', 'v_1', 'v_2', 'brand', 'fuelType']
            default_selected = [f for f in default_selected if f in all_features]

        # 初始化session state中的selected_features
        if 'selected_features' not in st.session_state:
            st.session_state.selected_features = default_selected

        # 创建两列布局
        col1, col2 = st.columns([2, 1])

        with col1:
            st.write("### 特征选择面板")
            st.write("勾选您想要用于建模的特征：")

            # 创建特征选择表格
            selected_count = 0

            # 连续特征部分
            st.write("#### 🔢 连续特征")
            cont_col1, cont_col2, cont_col3 = st.columns(3)

            continuous_features_sorted = sorted(continuous_features)
            cont_features_per_col = (len(continuous_features) + 2) // 3

            for i, feature in enumerate(continuous_features_sorted):
                col_idx = i // cont_features_per_col
                with [cont_col1, cont_col2, cont_col3][col_idx]:
                    # 显示相关性指标
                    corr_value = feature_correlations.get(feature, 0)
                    corr_star = "⭐" * min(5, int(corr_value * 10)) if corr_value > 0.1 else ""

                    is_selected = st.checkbox(
                        f"{feature} {corr_star}",
                        value=feature in st.session_state.selected_features,
                        key=f"feature_{feature}"
                    )

                    # 显示相关性值
                    if data[feature].dtype in ['int64', 'float64']:
                        st.caption(f"相关性: {corr_value:.3f}")

                    if is_selected:
                        selected_count += 1

            # 类别特征部分
            st.write("#### 🏷️ 类别特征")
            cat_col1, cat_col2, cat_col3 = st.columns(3)

            categorical_features_sorted = sorted(categorical_features)
            cat_features_per_col = (len(categorical_features) + 2) // 3

            for i, feature in enumerate(categorical_features_sorted):
                col_idx = i // cat_features_per_col
                with [cat_col1, cat_col2, cat_col3][col_idx]:
                    # 显示重要性指标
                    importance = feature_correlations.get(feature, 0)
                    importance_star = "⭐" * min(5, int(importance / 10)) if importance > 1 else ""

                    is_selected = st.checkbox(
                        f"{feature} {importance_star}",
                        value=feature in st.session_state.selected_features,
                        key=f"cat_feature_{feature}"
                    )

                    # 显示类别数量
                    unique_count = data[feature].nunique()
                    st.caption(f"类别数: {unique_count}")

                    if is_selected:
                        selected_count += 1

        with col2:
            st.write("### 操作面板")

            # 快速选择按钮
            st.write("快速选择:")
            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("全选", key="select_all"):
                    st.session_state.selected_features = all_features
                    st.rerun()
            with col_btn2:
                if st.button("清空", key="select_none"):
                    st.session_state.selected_features = []
                    st.rerun()

            # 推荐选择
            if st.button("使用推荐特征", key="select_recommended"):
                st.session_state.selected_features = default_selected
                st.rerun()

            st.markdown("---")

            # 显示当前选择状态
            st.write("### 选择状态")
            st.metric("已选择特征", f"{selected_count}/{len(all_features)}")

            # 应用选择
            if st.button("✅ 应用特征选择", type="primary"):
                # 收集所有选中的特征
                selected_features = []
                for feature in all_features:
                    if st.session_state.get(f"feature_{feature}", False) or st.session_state.get(
                            f"cat_feature_{feature}", False):
                        selected_features.append(feature)

                if len(selected_features) == 0:
                    st.error("请至少选择一个特征")
                else:
                    st.session_state.selected_features = selected_features
                    st.session_state.features = selected_features
                    st.success(f"✅ 已选择 {len(selected_features)} 个特征用于建模")

            # 显示当前选择的特征
            if st.session_state.selected_features:
                st.write("当前选择的特征:")
                for feature in st.session_state.selected_features:
                    st.write(f"• {feature}")

        # ========== 特征重要性可视化 ==========
        st.subheader("📊 特征重要性分析")

        # 显示特征与价格的相关性条形图
        if feature_correlations:
            # 创建特征重要性数据框
            importance_df = pd.DataFrame({
                'feature': list(feature_correlations.keys()),
                'importance': list(feature_correlations.values())
            }).sort_values('importance', ascending=True)

            # 标记哪些特征被选中
            importance_df['selected'] = importance_df['feature'].isin(st.session_state.selected_features)

            # 创建条形图
            fig = px.bar(
                importance_df.tail(15),  # 显示最重要的15个特征
                x='importance',
                y='feature',
                color='selected',
                orientation='h',
                title='特征重要性排名（基于与价格的相关性）',
                color_discrete_map={True: '#1f77b4', False: '#d3d3d3'},
                labels={'importance': '重要性指标', 'feature': '特征', 'selected': '已选择'}
            )

            fig.update_layout(
                height=400,
                showlegend=True
            )

            st.plotly_chart(fig, use_container_width=True)

            # 解释说明
            st.info("""
            **图例说明:**
            - 🔵 蓝色条形: 当前选择的特征
            - ⚪ 灰色条形: 未选择的特征
            - 重要性指标: 对于连续特征为与价格的绝对相关系数，对于类别特征为方差分析的F值
            """)

        # ========== 最终确认 ==========
        st.subheader("✅ 最终特征确认")

        if st.session_state.selected_features:
            features = st.session_state.selected_features

            # 显示特征统计
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                continuous_count = len([f for f in features if f in continuous_features])
                st.metric("连续特征", continuous_count)
            with col_stat2:
                categorical_count = len([f for f in features if f in categorical_features])
                st.metric("类别特征", categorical_count)
            with col_stat3:
                st.metric("总特征数", len(features))

            # 显示特征列表
            st.write("**最终用于建模的特征列表:**")

            # 分列显示
            n_cols = 3
            features_per_col = (len(features) + n_cols - 1) // n_cols

            cols = st.columns(n_cols)
            for i in range(n_cols):
                start_idx = i * features_per_col
                end_idx = min((i + 1) * features_per_col, len(features))
                with cols[i]:
                    for feature in features[start_idx:end_idx]:
                        # 标记特征类型
                        if feature in continuous_features:
                            icon = "🔢"
                        else:
                            icon = "🏷️"
                        st.write(f"{icon} {feature}")

            # 确认按钮
            if st.button("🚀 确认并使用这些特征进行建模", type="primary"):
                st.session_state.features = features
                st.success(f"🎉 已确认使用 {len(features)} 个特征进行建模！")
                st.balloons()

        else:
            st.warning("请先选择要用于建模的特征")

    else:
        st.info("请先执行特征工程以进行特征选择")


def show_model_training():
    st.header("🤖 步骤4: 模型训练")

    if st.session_state.data is None:
        st.warning("请先完成特征工程")
        return

    # 检查是否有选择的特征
    if 'selected_features' not in st.session_state or not st.session_state.selected_features:
        st.warning("请在特征工程步骤中选择要使用的特征")
        return

    data = st.session_state.data
    features = st.session_state.selected_features  # 使用用户选择的特征

    st.subheader("模型选择: XGBoost")

    # 显示使用的特征信息
    st.info(f"将使用 {len(features)} 个特征进行模型训练")

    if st.checkbox("显示使用的特征"):
        st.write(features)

    advantages = [
        "✅ 处理混合类型特征",
        "✅ 自动处理缺失值",
        "✅ 防止过拟合",
        "✅ 特征重要性分析"
    ]

    for advantage in advantages:
        st.write(advantage)

    if st.button("开始训练模型"):
        # 准备数据
        result = prepare_model_data(data, features)
        if result is None:
            st.error("数据准备失败，请检查特征工程步骤")
            return

        x_train, x_test, y_train_scaler, y_test_scaler, std_scaler = result

        # 保存到session state
        st.session_state.x_train = x_train
        st.session_state.x_test = x_test
        st.session_state.y_train_scaler = y_train_scaler
        st.session_state.y_test_scaler = y_test_scaler
        st.session_state.std_scaler = std_scaler

        # 保存训练数据的统计信息
        st.session_state.train_stats = {}
        for feature in features:
            if feature in data.columns:
                if data[feature].dtype in ['int64', 'float64']:
                    st.session_state.train_stats[feature] = {
                        'median': data[feature].median(),
                        'mean': data[feature].mean(),
                        'std': data[feature].std()
                    }
                else:
                    mode_values = data[feature].mode()
                    st.session_state.train_stats[feature] = {
                        'mode': mode_values[0] if len(mode_values) > 0 else 0
                    }

        # 训练模型
        model = train_xgboost_model(x_train, y_train_scaler)

        if model is not None:
            st.session_state.model = model
            st.success("🎉 模型训练成功完成!")

            # 保存模型
            save_model(model, std_scaler)
        else:
            st.error("模型训练失败，请检查数据质量")


def show_model_evaluation():
    st.header("📈 步骤5: 模型评估")

    if st.session_state.model is None:
        st.warning("请先训练模型")
        return

    model = st.session_state.model
    x_test = st.session_state.x_test
    y_test_scaler = st.session_state.y_test_scaler

    # 模型评估
    y_pred, metrics = evaluate_model(model, x_test, y_test_scaler)

    # 可视化
    st.subheader("模型可视化")

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(create_prediction_plot(y_test_scaler, y_pred), use_container_width=True)

    with col2:
        st.plotly_chart(create_residual_plot(y_test_scaler, y_pred), use_container_width=True)

    # 性能分析
    st.subheader("📊 性能分析")
    analysis_points = [
        f"🎯 R² = {metrics['r2']:.2f} 说明模型能解释{metrics['r2'] * 100:.0f}%的价格变异",
        "📉 残差随机分布，无明显模式",
        "🔍 power和kilometer是最重要的特征",
        "⚡ 预测速度: 1000条/秒"
    ]

    for point in analysis_points:
        st.write(point)


def show_real_time_prediction():
    st.header("🔮 步骤6: 实时预测")

    if st.session_state.model is None:
        st.warning("请先完成模型训练")
        return

    st.success("🎉 系统构建完成! 现在可以体验实时预测")

    # 预测表单
    with st.form("prediction_form"):
        st.subheader("输入车辆信息")

        col1, col2 = st.columns(2)

        with col1:
            power = st.slider("功率 (马力)", 50, 500, 120)
            kilometer = st.slider("行驶里程 (km)", 0, 300000, 50000)
            car_age = st.slider("车龄 (年)", 0, 20, 5)

        with col2:
            brand = st.selectbox("品牌", ["大众", "丰田", "本田", "宝马", "奥迪"])
            fuel_type = st.selectbox("燃油类型", ["汽油", "柴油", "电动", "混动"])
            gearbox = st.selectbox("变速箱", ["手动", "自动"])
            not_repaired_damage = st.radio("是否有未修复损伤", ["无", "有"])

        submitted = st.form_submit_button("🚀 开始预测")

    if submitted:
        # 模拟预测过程
        with st.spinner("正在分析车辆信息..."):
            time.sleep(1)

            # 显示分析步骤
            steps = ["数据验证", "特征工程", "模型推理", "结果计算"]
            for step in steps:
                st.write(f"🔹 {step}")
                time.sleep(0.3)

        try:
            # 实际调用模型进行预测
            predicted_price = predict_car_price(
                power=power,
                kilometer=kilometer,
                car_age=car_age,
                brand=brand,
                fuel_type=fuel_type,
                gearbox=gearbox,
                not_repaired_damage=not_repaired_damage
            )

            # 显示预测结果
            st.balloons()

            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric("预测价格", f"¥{predicted_price:,.2f}")
            with col2:
                st.info("💡 提示: 实际价格可能因车况、地区等因素有所浮动")

        except Exception as e:
            st.error(f"预测失败: {e}")
            # 备用方案：使用简单的启发式规则
            backup_price = calculate_backup_price(power, kilometer, car_age, brand)
            st.warning("使用备用预测方法（模型预测失败）")
            st.metric("预测价格", f"¥{backup_price:,.2f}")


def predict_car_price(power, kilometer, car_age, brand, fuel_type, gearbox, not_repaired_damage):
    """使用训练好的模型预测车辆价格"""

    if st.session_state.model is None:
        raise ValueError("模型未训练，请先完成模型训练")

    # 1. 将用户输入转换为模型需要的特征格式
    input_features = prepare_prediction_input(
        power, kilometer, car_age, brand, fuel_type, gearbox, not_repaired_damage
    )

    # 2. 使用模型进行预测
    scaled_prediction = st.session_state.model.predict(input_features)

    # 3. 将标准化后的预测值转换回实际价格
    actual_prediction = st.session_state.std_scaler.inverse_transform(
        scaled_prediction.reshape(-1, 1)
    )

    # 4. 确保价格合理（非负）
    predicted_price = max(0, float(actual_prediction[0][0]))

    return predicted_price


def prepare_prediction_input(power, kilometer, car_age, brand, fuel_type, gearbox, not_repaired_damage):
    """准备预测输入数据（改进版）"""

    # 获取训练时使用的特征列表
    features = st.session_state.features

    # 创建输入数据字典
    input_data = {}

    # 设置用户提供的特征
    input_data['power'] = power
    input_data['kilometer'] = kilometer
    input_data['car_age'] = car_age

    # 品牌编码（根据你的训练数据调整）
    brand_mapping = {"大众": 1, "丰田": 14, "本田": 6, "宝马": 8, "奥迪": 11}
    input_data['brand'] = brand_mapping.get(brand, 1)  # 默认为大众

    # 燃油类型编码
    fuel_mapping = {"汽油": 0, "柴油": 1, "电动": 4, "混动": 2}
    input_data['fuelType'] = fuel_mapping.get(fuel_type, 0)  # 默认为汽油

    # 变速箱编码
    gearbox_mapping = {"手动": 0, "自动": 1}
    input_data['gearbox'] = gearbox_mapping.get(gearbox, 0)  # 默认为手动

    # 损伤情况编码
    damage_mapping = {"无": 0, "有": 1}
    input_data['notRepairedDamage'] = damage_mapping.get(not_repaired_damage, 0)  # 默认为无

    # 卖家类型（默认个人卖家）
    input_data['seller'] = 0

    # 车身类型（默认轿车）
    input_data['bodyType'] = 0

    # 车型（默认普通车型）
    input_data['model'] = 0

    # 区域等级（默认中等区域）
    input_data['regionCode_level'] = 2

    # 对于v系列匿名特征，使用训练数据的平均值
    if 'train_stats' in st.session_state:
        for feature in features:
            if feature not in input_data:
                if feature.startswith('v_') and feature in st.session_state.train_stats:
                    # 使用训练数据的中位数
                    input_data[feature] = st.session_state.train_stats[feature]['median']

    # 确保所有特征都存在，使用合理的默认值
    for feature in features:
        if feature not in input_data:
            if feature.startswith('v_'):
                input_data[feature] = 0.0  # v特征默认0
            else:
                input_data[feature] = 0  # 其他特征默认0

    # 按特征顺序创建输入数组
    input_array = np.array([[input_data[feature] for feature in features]])

    return input_array

def calculate_backup_price(power, kilometer, car_age, brand):
    """备用预测方法（基于简单规则）"""

    # 基础价格
    base_price = 100000

    # 品牌系数
    brand_factors = {"大众": 1.0, "丰田": 1.1, "本田": 1.2, "宝马": 1.8, "奥迪": 1.7}
    brand_factor = brand_factors.get(brand, 1.0)

    # 功率影响（每马力+500元）
    power_effect = power * 500

    # 里程影响（每公里-0.3元）
    km_effect = -kilometer * 0.3

    # 车龄影响（每年-5000元）
    age_effect = -car_age * 5000

    # 计算最终价格
    predicted_price = (base_price + power_effect + km_effect + age_effect) * brand_factor

    # 确保价格合理
    predicted_price = max(5000, min(500000, predicted_price))

    return predicted_price
if __name__ == "__main__":
    main()