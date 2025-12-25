import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# ===================== 全局配置 =====================
st.set_page_config(
    page_title="学生成绩分析与预测系统 - 首页",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ===================== 核心函数：会话状态+数据加载 =====================
def load_data_from_upload(uploaded_file):
    if uploaded_file is None:
        return None
    
    encodings = ["utf-8", "gbk", "utf-8-sig", "gb2312"]
    try:
        for encoding in encodings:
            try:
                df = pd.read_csv(uploaded_file, encoding=encoding)
                # 数据预处理
                numeric_cols = ["每周学习时长（小时）", "上课出勤率", "期中考试分数", "作业完成率", "期末考试分数"]
                existing_numeric_cols = [col for col in numeric_cols if col in df.columns]
                df[existing_numeric_cols] = df[existing_numeric_cols].apply(
                    pd.to_numeric, errors="coerce"
                )
                # 会话状态保存数据
                st.session_state["uploaded_file"] = uploaded_file
                st.session_state["df"] = df
                st.session_state["file_name"] = uploaded_file.name
                st.success(f"✅ 文件上传成功！共 {len(df)} 条学生记录（编码：{encoding}）")
                return df
            except UnicodeDecodeError:
                continue
        
        st.error(f"❌ 无法读取文件！已尝试编码：{', '.join(encodings)}")
        return None
    except Exception as e:
        st.error(f"❌ 数据处理异常：{str(e)}")
        return None

# ------------------- 页面主体：原生组件实现 -------------------
st.title("学生成绩分析与预测系统")
st.divider()  # 原生分隔线，替代CSS间距

# 1. 会话状态检查：优先复用数据
if "df" in st.session_state and st.session_state["df"] is not None:
    df = st.session_state["df"]
    file_name = st.session_state["file_name"]
    # 原生文本提示，无CSS
    st.subheader(f"📁 已加载数据文件：{file_name}")
    st.info(f"✅ 无需重新上传，当前使用 {len(df)} 条学生记录进行分析")
    
    # 原生按钮：重新上传
    if st.button("🔄 重新上传数据文件", type="secondary"):
        del st.session_state["df"], st.session_state["uploaded_file"], st.session_state["file_name"]
        st.rerun()

# 2. 无数据：原生文件上传组件
else:
    st.subheader("📁 本地文件上传")
    uploaded_file = st.file_uploader(
        "请选择学生数据CSV文件（支持utf-8/gbk编码）",
        type=["csv"],
        accept_multiple_files=False,
        help="文件需包含：专业、性别、每周学习时长、上课出勤率、期中/期末考试分数、作业完成率"
    )
    if uploaded_file is not None:
        df = load_data_from_upload(uploaded_file)

# ===================== 项目介绍+图表：纯原生组件 =====================
if "df" in st.session_state and st.session_state["df"] is not None:
    df = st.session_state["df"]
    file_name = st.session_state["file_name"]
    
    # 原生分栏：左3右1.2，带间距
    col_left, col_right = st.columns([3, 1.2], gap="medium")

    with col_left:
        # 1. 项目概述（原生文本）
        st.header("一、项目概述")
        st.write(
            f"本系统基于 **{len(df)} 条学生数据**（来自文件：{file_name}），通过数据可视化和机器学习技术，"
            "实现专业学业分析与期末成绩预测，帮助教育工作者和学生直观了解学习状态。"
        )

        # 2. 主要特点
        st.subheader("主要特点")
        feature_container = st.container()  # 原生容器
        with feature_container:
            st.markdown("""
            - 📊 **灵活文件上传**：支持本地CSV文件选择，自动适配编码
            - 🔍 **专业分析**：多维度统计各专业学习指标与成绩分布
            - 🧠 **智能预测**：基于学生学习特征预测期末成绩
            - 💡 **个性化建议**：根据预测结果提供针对性学习反馈
            """)

        # 3. 项目目标
        st.header("二、项目目标")
        goal_col1, goal_col2, goal_col3 = st.columns(3, gap="small")

        # 目标一：原生容器+文本
        with goal_col1:
            goal1 = st.container()
            with goal1:
                st.subheader("🎯 目标一")
                st.write("分析影响因素")
                st.markdown("""
                - 识别关键学习指标
                - 探索成绩相关因素
                - 辅助教学决策
                """)

        # 目标二：同上
        with goal_col2:
            goal2 = st.container()
            with goal2:
                st.subheader("✅ 目标二")
                st.write("可视化展示")
                st.markdown("""
                - 专业对比分析
                - 性别差异研究
                - 学习情况识别
                """)

        # 目标三：同上
        with goal_col3:
            goal3 = st.container()
            with goal3:
                st.subheader("🔮 目标三")
                st.write("成绩预测")
                st.markdown("""
                - 机器学习模型
                - 个性化成绩
                - 及时干预预警
                """)

        # 4. 技术架构
        st.header("三、技术架构")
        tech_col1, tech_col2, tech_col3, tech_col4 = st.columns(4, gap="small")

        # 技术1：原生容器
        with tech_col1:
            tech1 = st.container()
            with tech1:
                st.subheader("前端框架")
                st.write("Streamlit")

        # 技术2：同上
        with tech_col2:
            tech2 = st.container()
            with tech2:
                st.subheader("数据处理")
                st.write("Pandas\nNumPy")

        # 技术3：同上
        with tech_col3:
            tech3 = st.container()
            with tech3:
                st.subheader("可视化")
                st.write("Plotly\nMatplotlib")

        # 技术4：同上
        with tech_col4:
            tech4 = st.container()
            with tech4:
                st.subheader("机器学习")
                st.write("Scikit-Learn")

    # 右侧：原生图表
    with col_right:
        st.subheader("📈 数据预览图表")

        # 1. 各专业分数对比
        st.markdown("### 1. 各专业分数对比")
        major_score = df.groupby("专业").agg({
            "期中考试分数": "mean",
            "期末考试分数": "mean"
        }).round(2).reset_index()

        fig_score = px.bar(
            major_score.melt(
                id_vars="专业", 
                value_vars=["期中考试分数", "期末考试分数"],
                var_name="考试类型", 
                value_name="平均分"
            ),
            x="平均分",
            y="专业",
            color="考试类型",
            barmode="group",
            title="各专业期中/期末平均分",
            color_discrete_map={"期中考试分数": "#2ecc71", "期末考试分数": "#e74c3c"},
            height=300
        )
        # Plotly原生配置
        fig_score.update_layout(
            title_font={"size": 14, "weight": "bold"},
            legend_font={"size": 12},
            xaxis_title="平均分（分）",
            yaxis_title="专业",
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_score, use_container_width=True)

        # 2. 各专业性别分布
        st.markdown("### 2. 各专业性别分布")
        gender_dist = df.groupby(["专业", "性别"]).size().reset_index(name="人数")

        fig_gender = px.bar(
            gender_dist,
            x="人数",
            y="专业",
            color="性别",
            barmode="group",
            title="各专业男女生人数",
            color_discrete_map={"男": "#1f77b4", "女": "#ff7f0e"},
            height=300
        )
        fig_gender.update_layout(
            title_font={"size": 14, "weight": "bold"},
            legend_font={"size": 12},
            xaxis_title="人数（人）",
            yaxis_title="专业",
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_gender, use_container_width=True)

# 无数据时：原生分栏实现居中提示
else:
    # 三列布局：左右空栏，中间放提示，实现居中
    col_empty1, col_center, col_empty2 = st.columns([1, 2, 1])
    with col_center:
        st.markdown("### 请先上传CSV文件以加载数据")
        st.write("文件需包含以下列：")
        st.markdown("""
        - 专业、性别
        - 每周学习时长（小时）
        - 上课出勤率
        - 期中考试分数、期末考试分数
        - 作业完成率
        """)
