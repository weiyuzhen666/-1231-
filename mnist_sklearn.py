import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("手写数字识别 - 使用RandomForest")
print("=" * 60)

print("\n第1步: 加载数据")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
sample_submit = pd.read_csv('sample_submission.csv')

print(f"训练集: {train_df.shape}")
print(f"测试集: {test_df.shape}")

y_train = train_df['label'].values
X_train = train_df.drop('label', axis=1).values
X_test = test_df.values

print(f"\ny_train 标签分布:")
print(pd.Series(y_train).value_counts().sort_index())

print("\n第2步: 数据预处理")
X_train = X_train / 255.0
X_test = X_test / 255.0

print(f"X_train 范围: [{X_train.min():.3f}, {X_train.max():.3f}]")

print("\n第3步: 训练模型")
print("训练Random Forest模型（100棵树）...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("模型训练完成！")

print("\n第4步: 评估训练集准确率")
train_accuracy = model.score(X_train, y_train)
print(f"训练集准确率: {train_accuracy:.4f}")

print("\n第5步: 生成预测结果")
predictions = model.predict(X_test)

print("\n第6步: 创建提交文件")
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions) + 1),
    'Label': predictions
})

print(f"提交文件形状: {submission.shape}")
print(f"预测标签分布:")
print(submission['Label'].value_counts().sort_index())

submission.to_csv('submission.csv', index=False)
print("\n提交文件已保存为: submission.csv")

print("\n提交文件前10行:")
print(submission.head(10))

print(f"\n提交文件行数: {len(submission)}")
print(f"期望行数: 28000")
print(f"匹配: {'OK' if len(submission) == 28000 else 'ERROR'}")

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
