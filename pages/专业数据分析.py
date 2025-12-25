import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# ===================== 全局配置 =====================
st.set_page_config(
    page_title="学生成绩分析与预测系统 - 专业数据分析",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================== 统一数据加载 =====================
@st.cache_data(show_spinner="正在加载数据...")
def load_data():
    csv_file = "student_data_adjusted_rounded.csv"  # 唯一数据源
    encodings = ["utf-8", "gbk", "utf-8-sig", "gb2312"]
    
    try:
        if not os.path.exists(csv_file):
            st.error(f"❌ 未找到数据表：{csv_file}")
            st.error(f"请将数据表放在根目录（与「项目介绍.py」同级）")
            st.stop()
        
        for encoding in encodings:
            try:
                df = pd.read_csv(csv_file, encoding=encoding)
                numeric_cols = ["每周学习时长（小时）", "上课出勤率", "期中考试分数", "作业完成率", "期末考试分数"]
                existing_numeric_cols = [col for col in numeric_cols if col in df.columns]
                df[existing_numeric_cols] = df[existing_numeric_cols].apply(
                    pd.to_numeric, errors="coerce"
                )
                return df
            except UnicodeDecodeError:
                continue
        
        st.error(f"❌ 无法读取数据表！已尝试编码：{', '.join(encodings)}")
        st.stop()
    
    except Exception as e:
        st.error(f"❌ 数据加载异常：{str(e)}")
        st.stop()

# 加载统一数据
df = load_data()

# ===================== 专业数据分析内容 =====================
st.title("📚 专业数据分析")
st.markdown(f"**数据来源**：student_data_adjusted_rounded.csv（共 {len(df)} 条学生记录）")
st.divider()

# 1. 各专业核心学习指标统计
st.subheader("1. 各专业核心学习指标统计")
major_stats = df.groupby("专业").agg({
    "每周学习时长（小时）": ["mean", "count"],
    "期中考试分数": "mean",
    "期末考试分数": "mean",
    "上课出勤率": "mean"
}).round(2)
major_stats.columns = ["每周平均学时", "专业人数", "期中平均分", "期末平均分", "平均出勤率"]
major_stats = major_stats.reset_index()
st.table(major_stats[["专业", "专业人数", "每周平均学时", "期中平均分", "期末平均分"]])

# 2. 各专业男女性别比例
st.subheader("2. 各专业男女性别比例")
gender_dist = df.groupby(["专业", "性别"]).size().reset_index(name="人数")
major_total = gender_dist.groupby("专业")["人数"].sum().reset_index(name="总人数")
gender_dist = gender_dist.merge(major_total, on="专业")
gender_dist["比例"] = (gender_dist["人数"] / gender_dist["总人数"]).round(3) * 100

fig_gender = px.bar(
    gender_dist, 
    x="专业", 
    y="人数", 
    color="性别",
    barmode="group", 
    title="各专业男女生人数分布（含比例）",
    color_discrete_map={"男": "#1f77b4", "女": "#ff7f0e"},
    text="比例"
)
fig_gender.update_traces(texttemplate="%{text}%", textposition="auto")
st.plotly_chart(fig_gender, use_container_width=True)

# 3. 各专业期中-期末分数趋势
st.subheader("3. 各专业期中-期末分数趋势")
score_long = major_stats.melt(
    id_vars="专业", 
    value_vars=["期中平均分", "期末平均分"],
    var_name="考试类型", 
    value_name="分数"
)

# 缩小Y轴范围，聚焦实际分数区间
min_score = score_long["分数"].min() - 3
max_score = score_long["分数"].max() + 3
min_score = max(min_score, 0)

# 创建折线图
fig_score = px.line(
    score_long, 
    x="专业", 
    y="分数", 
    color="考试类型",
    markers=True,
    title="各专业期中/期末分数对比",
    range_y=[min_score, max_score],
    line_dash="考试类型",
    line_dash_map={"期中平均分": "solid", "期末平均分": "dash"},
    color_discrete_map={"期中平均分": "#2ecc71", "期末平均分": "#e74c3c"}
)

# 配置线条和标记点样式（Plotly原生配置）
fig_score.update_traces(
    line=dict(width=3),
    marker=dict(size=8),
    hovertemplate="专业：%{x}<br>%{name}：%{y:.1f}分"
)

st.plotly_chart(fig_score, use_container_width=True)

# 4. 各专业平均上课出勤率
st.subheader("4. 各专业平均上课出勤率")
fig_attendance = px.bar(
    major_stats, 
    x="专业", 
    y="平均出勤率",
    color="平均出勤率", 
    color_continuous_scale="Blues",
    title="各专业平均上课出勤率",
    range_y=[0.6, 1.0],
    text="平均出勤率"
)
fig_attendance.update_traces(texttemplate="%{text:.1%}", textposition="auto")
st.plotly_chart(fig_attendance, use_container_width=True)

# 5. 热门专业专项分析（人数最多）
st.subheader("5. 热门专业专项分析（人数最多）")
top_major = major_stats.loc[major_stats["专业人数"].idxmax(), "专业"]
top_major_data = major_stats[major_stats["专业"] == top_major].iloc[0]

# 原生容器展示热门专业信息
top_major_container = st.container()
with top_major_container:
    st.markdown(f"### 当前热门专业：{top_major}")
    st.markdown(f"""
    - 📊 专业人数：{int(top_major_data["专业人数"])} 人
    - ⏰ 每周平均学时：{top_major_data["每周平均学时"]} 小时
    - 📝 期中平均分：{top_major_data["期中平均分"]} 分
    - 🎯 期末平均分：{top_major_data["期末平均分"]} 分
    - 📅 平均出勤率：{top_major_data["平均出勤率"]:.1%}
    """)

# 热门专业双Y轴指标对比
fig_top_major = go.Figure()
fig_top_major.add_trace(go.Bar(
    x=[top_major],
    y=[top_major_data["期末平均分"]],
    name="期末平均分",
    yaxis="y1",
    marker_color="#3498db",
    text=[f"{top_major_data['期末平均分']:.1f}分"],
    textposition="auto"
))
fig_top_major.add_trace(go.Scatter(
    x=[top_major],
    y=[top_major_data["平均出勤率"]],
    name="平均出勤率",
    yaxis="y2",
    mode="markers+lines+text",
    marker=dict(size=15, color="#e74c3c"),
    text=[f"{top_major_data['平均出勤率']:.1%}"],
    textposition="top center"
))
fig_top_major.update_layout(
    title=f"{top_major}核心指标对比（统一数据）",
    yaxis=dict(
        title=dict(
            text="期末考试平均分（分）",
            font=dict(color="#3498db")
        ),
        tickfont=dict(color="#3498db"),
        range=[0, 100]
    ),
    yaxis2=dict(
        title=dict(
            text="平均出勤率",
            font=dict(color="#e74c3c")
        ),
        tickfont=dict(color="#e74c3c"),
        range=[0, 1],
        overlaying="y",
        side="right"
    ),
    legend=dict(x=0.01, y=0.99)
)
st.plotly_chart(fig_top_major, use_container_width=True)
