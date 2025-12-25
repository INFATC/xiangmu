import pandas as pd
from sklearn.ensemble import RandomForestRegressor  # 替换为回归器
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import pickle

# 自动适配编码读取CSV（解决中文编码问题）
def read_csv_with_auto_encoding(file_path):
    encodings = ['utf-8', 'gbk', 'utf-8-sig', 'gb2312']
    for enc in encodings:
        try:
            return pd.read_csv(file_path, encoding=enc)
        except:
            continue
    raise ValueError("无法识别文件编码，请检查CSV文件格式")

# 1. 读取并处理数据
student_df = read_csv_with_auto_encoding('student_data_adjusted_rounded.csv')
student_df.dropna(inplace=True)  # 删除缺失值

# 2. 特征和目标变量（目标改为「期末考试分数」这个连续值）
features = student_df[['性别', '专业', '每周学习时长（小时）', '上课出勤率', '期中考试分数', '作业完成率']]
target = student_df['期末考试分数']  # 直接预测具体分数，而非等级

# 3. 分类特征独热编码（与之前一致）
features_encoded = pd.get_dummies(features, columns=['性别', '专业'], prefix=['性别', '专业'], drop_first=False)

# 4. 划分训练集/测试集
x_train, x_test, y_train, y_test = train_test_split(
    features_encoded, 
    target,  # 目标是具体分数
    train_size=0.8,
    random_state=42
)

# 5. 训练回归模型（核心修改：Classifier→Regressor）
rfr = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
rfr.fit(x_train, y_train)

# 6. 模型评估（回归模型用MAE和R²评估，而非准确率）
y_pred = rfr.predict(x_test)
mae = mean_absolute_error(y_test, y_pred)  # 平均绝对误差（越小越好）
r2 = r2_score(y_test, y_pred)              # 拟合优度（越接近1越好）
print(f"模型平均绝对误差：{mae:.2f}分")
print(f"模型拟合优度R²：{r2:.4f}")

# 7. 保存回归模型（文件名保持一致，直接替换旧模型）
with open('student_rfc_model.pkl', 'wb') as f:
    pickle.dump(rfr, f)

# 保存元数据（仅需特征列名，无需等级标签）
meta_info = {
    "feature_names": features_encoded.columns.tolist()
}
with open('output_uniques.pkl', 'wb') as f:
    pickle.dump(meta_info, f)

print("✅ 回归模型保存成功！现在可预测具体期末分数")
