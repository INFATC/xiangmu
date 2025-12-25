import streamlit as st
import pandas as pd
import pickle
from typing import Dict

# ------------------- 全局配置 -------------------
st.set_page_config(
    page_title="学生期末成绩预测系统",
    page_icon="📚",
    layout="wide",  # 宽布局，适配左右分栏
    initial_sidebar_state="collapsed"
)

MODEL_PATH = "student_rfc_model.pkl"
META_PATH = "output_uniques.pkl"

GENDER_OPTIONS = ["男", "女"]
MAJOR_OPTIONS = [
    "计算机科学与技术",
    "电子信息工程",
    "机械设计制造及其自动化",
    "工商管理",
    "汉语言文学"
]

# ------------------- 初始化会话状态 -------------------
if "student_id" not in st.session_state:
    st.session_state.student_id = "2023000001"
if "gender" not in st.session_state:
    st.session_state.gender = "男"
if "major" not in st.session_state:
    st.session_state.major = MAJOR_OPTIONS[0]
if "study_hours" not in st.session_state:
    st.session_state.study_hours = 10.0
if "attendance" not in st.session_state:
    st.session_state.attendance = 85
if "midterm_score" not in st.session_state:
    st.session_state.midterm_score = 70
if "homework_rate" not in st.session_state:
    st.session_state.homework_rate = 80

# ------------------- 工具函数 -------------------
@st.cache_resource
def load_regression_model():
    """加载回归模型"""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        with open(META_PATH, 'rb') as f:
            meta_info = pickle.load(f)
        feature_names = meta_info["feature_names"]
        return model, feature_names
    except FileNotFoundError:
        st.error("❌ 模型文件未找到！请先运行回归模型训练代码生成：")
        st.error("- student_rfc_model.pkl（回归模型文件）")
        st.error("- output_uniques.pkl（元数据文件）")
        st.stop()
    except Exception as e:
        st.error(f"❌ 加载资源失败：{str(e)}")
        st.stop()

def format_input_data(input_dict: Dict, feature_names: list) -> pd.DataFrame:
    """格式化输入数据"""
    input_df = pd.DataFrame([input_dict])
    input_encoded = pd.get_dummies(
        input_df,
        columns=["性别", "专业"],
        prefix=["性别", "专业"],
        drop_first=False
    )
    missing_features = set(feature_names) - set(input_encoded.columns)
    for feat in missing_features:
        input_encoded[feat] = 0
    return input_encoded[feature_names]

def reset_inputs():
    """重置所有输入"""
    st.session_state.student_id = "2023000001"
    st.session_state.gender = "男"
    st.session_state.major = MAJOR_OPTIONS[0]
    st.session_state.study_hours = 10.0
    st.session_state.attendance = 85
    st.session_state.midterm_score = 70
    st.session_state.homework_rate = 80

# ------------------- 界面主体（左右分栏核心） -------------------
def main():
    st.title("📊 学生期末成绩预测系统")
   
    st.divider()

    # 加载模型
    model, feature_names = load_regression_model()

    # 核心：左右分栏布局（左1:右2比例，左窄右宽）
    col_left, col_right = st.columns([1, 2], gap="medium")

    # ========== 左栏：学生基础信息（学号、性别、专业） ==========
    with col_left:
        st.subheader("📝 学生基础信息")
        # 学号（仅保留key，自动读取session_state默认值）
        student_id = st.text_input(
            label="学号",
            placeholder="例如：2024001",
            help="输入学生唯一学号",
            key="student_id"
        )
        st.markdown("---")  # 分隔线
        # 性别（仅保留key）
        gender = st.radio(
            label="性别",
            options=GENDER_OPTIONS,
            horizontal=True,
            key="gender"
        )
        st.markdown("---")  # 分隔线
        # 专业（仅保留key）
        major = st.selectbox(
            label="专业",
            options=MAJOR_OPTIONS,
            help="选择所属专业",
            key="major"
        )

    # ========== 右栏：滑块+重置按钮+成绩展示 ==========
    with col_right:
        st.subheader("🎚️ 学习数据调整")
        
        # 滑块区域（仅保留key）
        study_hours = st.slider(
            label="每周学习时长（小时）",
            min_value=0.0,
            max_value=30.0,
            step=0.5,
            key="study_hours"
        )
        attendance = st.slider(
            label="上课出勤率（%）",
            min_value=0,
            max_value=100,
            step=1,
            key="attendance"
        )
        midterm_score = st.slider(
            label="期中考试分数",
            min_value=0,
            max_value=100,
            step=1,
            key="midterm_score"
        )
        homework_rate = st.slider(
            label="作业完成率（%）",
            min_value=0,
            max_value=100,
            step=1,
            key="homework_rate"
        )

        # 重置按钮（紧凑显示）
        st.button(
            label="🔄 重置所有输入",
            on_click=reset_inputs,
            use_container_width=True,
            type="secondary"
        )

        st.markdown("---")  # 分隔线

        # ========== 成绩展示区域（原生组件，无自定义样式） ==========
        if student_id:
            # 收集输入数据
            input_data = {
                "性别": gender,
                "专业": major,
                "每周学习时长（小时）": study_hours,
                "上课出勤率": attendance,
                "期中考试分数": midterm_score,
                "作业完成率": homework_rate
            }
            # 格式化+预测
            formatted_data = format_input_data(input_data, feature_names)
            pred_score = model.predict(formatted_data)[0]
            pred_score = round(max(0, min(100, pred_score)), 1)

            # 原生容器展示预测结果
            result_container = st.container()
            with result_container:
                st.markdown("### 📈 期末预测分数")
                st.markdown(f"# {pred_score} 分")
                st.markdown("基于当前学习数据实时计算")
        else:
            st.warning("⚠️ 请先输入学号查看预测结果")

if __name__ == "__main__":
    main()
