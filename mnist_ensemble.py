import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

print("=" * 60)
print("手写数字识别 - 集成学习优化")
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

print(f"X_train 范围: [{X_train.min():.3f}, {X_train.max():.3f}]")

print("\n第3步: 构建多个基础模型")

# 模型1: 随机森林
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=25,
    min_samples_split=3,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# 模型2: 极端随机树
et_model = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=25,
    min_samples_split=3,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# 模型3: 梯度提升
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=10,
    min_samples_split=3,
    min_samples_leaf=2,
    random_state=42
)

print("\n第4步: 评估基础模型")

kf = KFold(n_splits=5, shuffle=True, random_state=42)

print("评估随机森林...")
rf_scores = cross_val_score(rf_model, X_train, y_train, cv=kf, scoring='accuracy', n_jobs=-1)
print(f"随机森林 5折交叉验证准确率: {np.mean(rf_scores):.4f} ± {np.std(rf_scores):.4f}")

print("\n评估极端随机树...")
et_scores = cross_val_score(et_model, X_train, y_train, cv=kf, scoring='accuracy', n_jobs=-1)
print(f"极端随机树 5折交叉验证准确率: {np.mean(et_scores):.4f} ± {np.std(et_scores):.4f}")

print("\n评估梯度提升...")
gb_scores = cross_val_score(gb_model, X_train, y_train, cv=kf, scoring='accuracy', n_jobs=-1)
print(f"梯度提升 5折交叉验证准确率: {np.mean(gb_scores):.4f} ± {np.std(gb_scores):.4f}")

print("\n第5步: 训练集成模型")

# 训练所有基础模型
print("训练随机森林...")
rf_model.fit(X_train, y_train)

print("训练极端随机树...")
et_model.fit(X_train, y_train)

print("训练梯度提升...")
gb_model.fit(X_train, y_train)

print("\n第6步: 集成预测")

# 获取基础模型的预测
rf_pred = rf_model.predict(X_train)
rf_prob = rf_model.predict_proba(X_train)

et_pred = et_model.predict(X_train)
et_prob = et_model.predict_proba(X_train)

gb_pred = gb_model.predict(X_train)
gb_prob = gb_model.predict_proba(X_train)

# 评估基础模型在训练集上的表现
print(f"随机森林训练集准确率: {accuracy_score(y_train, rf_pred):.4f}")
print(f"极端随机树训练集准确率: {accuracy_score(y_train, et_pred):.4f}")
print(f"梯度提升训练集准确率: {accuracy_score(y_train, gb_pred):.4f}")

# 集成方法1: 硬投票
print("\n集成方法1: 硬投票")
ensemble_pred = []
for i in range(len(X_train)):
    votes = [rf_pred[i], et_pred[i], gb_pred[i]]
    ensemble_pred.append(max(set(votes), key=votes.count))
print(f"硬投票准确率: {accuracy_score(y_train, ensemble_pred):.4f}")

# 集成方法2: 软投票（概率平均）
print("集成方法2: 软投票")
ensemble_prob = (rf_prob + et_prob + gb_prob) / 3
ensemble_prob_pred = np.argmax(ensemble_prob, axis=1)
print(f"软投票准确率: {accuracy_score(y_train, ensemble_prob_pred):.4f}")

# 集成方法3: 加权投票（基于交叉验证分数）
print("集成方法3: 加权投票")
weights = [np.mean(rf_scores), np.mean(et_scores), np.mean(gb_scores)]
weights = [w / sum(weights) for w in weights]
print(f"投票权重: RF={weights[0]:.3f}, ET={weights[1]:.3f}, GB={weights[2]:.3f}")

weighted_prob = weights[0] * rf_prob + weights[1] * et_prob + weights[2] * gb_prob
weighted_pred = np.argmax(weighted_prob, axis=1)
print(f"加权投票准确率: {accuracy_score(y_train, weighted_pred):.4f}")

print("\n第7步: 对测试集进行预测")

# 获取测试集预测概率
rf_test_prob = rf_model.predict_proba(X_test)
et_test_prob = et_model.predict_proba(X_test)
gb_test_prob = gb_model.predict_proba(X_test)

# 使用加权投票进行集成
weighted_test_prob = weights[0] * rf_test_prob + weights[1] * et_test_prob + weights[2] * gb_test_prob
final_predictions = np.argmax(weighted_test_prob, axis=1)

print("\n第8步: 创建提交文件")
submission = pd.DataFrame({
    'ImageId': range(1, len(final_predictions) + 1),
    'Label': final_predictions
})

print(f"提交文件形状: {submission.shape}")
print(f"预测标签分布:")
print(submission['Label'].value_counts().sort_index())

submission.to_csv('submission_ensemble.csv', index=False)
print("\n提交文件已保存为: submission_ensemble.csv")

print("\n提交文件前10行:")
print(submission.head(10))

print(f"\n提交文件行数: {len(submission)}")
print(f"期望行数: 28000")
print(f"匹配: {'OK' if len(submission) == 28000 else 'ERROR'}")

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
