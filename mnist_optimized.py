import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import accuracy_score

print("=" * 60)
print("手写数字识别 - 快速优化")
print("=" * 60)

print("\n第1步: 加载数据")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print(f"训练集: {train_df.shape}")
print(f"测试集: {test_df.shape}")

y_train = train_df['label'].values
X_train = train_df.drop('label', axis=1).values
X_test = test_df.values

print("\n第2步: 数据预处理")
X_train = X_train / 255.0
X_test = X_test / 255.0

print("\n第3步: 构建优化模型")

# 模型1: 优化的随机森林
rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=20,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

# 模型2: 优化的极端随机树
et_model = ExtraTreesClassifier(
    n_estimators=150,
    max_depth=20,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features='sqrt',
    bootstrap=False,
    random_state=42,
    n_jobs=-1
)

print("\n第4步: 训练模型")

print("训练随机森林...")
rf_model.fit(X_train, y_train)
print(f"随机森林 OOB准确率: {rf_model.oob_score_:.4f}")

print("\n训练极端随机树...")
et_model.fit(X_train, y_train)

print("\n第5步: 集成预测")

# 获取训练集预测
rf_pred = rf_model.predict(X_train)
et_pred = et_model.predict(X_train)

print(f"随机森林训练准确率: {accuracy_score(y_train, rf_pred):.4f}")
print(f"极端随机树训练准确率: {accuracy_score(y_train, et_pred):.4f}")

# 软投票集成
print("\n集成预测: 软投票")
rf_prob = rf_model.predict_proba(X_train)
et_prob = et_model.predict_proba(X_train)

ensemble_prob = (rf_prob + et_prob) / 2
ensemble_pred = np.argmax(ensemble_prob, axis=1)
print(f"集成准确率: {accuracy_score(y_train, ensemble_pred):.4f}")

print("\n第6步: 对测试集进行预测")

# 获取测试集预测概率
rf_test_prob = rf_model.predict_proba(X_test)
et_test_prob = et_model.predict_proba(X_test)

# 软投票集成
ensemble_test_prob = (rf_test_prob + et_test_prob) / 2
final_predictions = np.argmax(ensemble_test_prob, axis=1)

print("\n第7步: 创建提交文件")
submission = pd.DataFrame({
    'ImageId': range(1, len(final_predictions) + 1),
    'Label': final_predictions
})

print(f"提交文件形状: {submission.shape}")
print(f"预测标签分布:")
print(submission['Label'].value_counts().sort_index())

submission.to_csv('submission_optimized.csv', index=False)
print("\n提交文件已保存为: submission_optimized.csv")

print("\n提交文件前10行:")
print(submission.head(10))

print(f"\n提交文件行数: {len(submission)}")
print(f"期望行数: 28000")
print(f"匹配: {'OK' if len(submission) == 28000 else 'ERROR'}")

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
