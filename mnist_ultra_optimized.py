import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

print("=" * 60)
print("手写数字识别 - 终极优化")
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

print("\n第3步: 构建高级集成模型")

# 模型1: 优化的随机森林
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=25,
    min_samples_split=3,
    min_samples_leaf=2,
    max_features='sqrt',
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

# 模型2: 优化的极端随机树
et_model = ExtraTreesClassifier(
    n_estimators=200,
    max_depth=25,
    min_samples_split=3,
    min_samples_leaf=2,
    max_features='sqrt',
    bootstrap=False,
    random_state=42,
    n_jobs=-1
)

# 模型3: 梯度提升
gb_model = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=10,
    min_samples_split=3,
    min_samples_leaf=2,
    subsample=0.8,
    random_state=42
)

print("\n第4步: 训练模型")

print("训练随机森林...")
rf_model.fit(X_train, y_train)
print(f"随机森林 OOB准确率: {rf_model.oob_score_:.4f}")

print("\n训练极端随机树...")
et_model.fit(X_train, y_train)

print("\n训练梯度提升...")
gb_model.fit(X_train, y_train)

print("\n第5步: 评估模型")

rf_pred = rf_model.predict(X_train)
et_pred = et_model.predict(X_train)
gb_pred = gb_model.predict(X_train)

print(f"随机森林训练准确率: {accuracy_score(y_train, rf_pred):.4f}")
print(f"极端随机树训练准确率: {accuracy_score(y_train, et_pred):.4f}")
print(f"梯度提升训练准确率: {accuracy_score(y_train, gb_pred):.4f}")

print("\n第6步: 高级集成策略")

# 获取概率预测
rf_prob = rf_model.predict_proba(X_train)
et_prob = et_model.predict_proba(X_train)
gb_prob = gb_model.predict_proba(X_train)

# 方法1: 软投票（平均）
ensemble_prob_avg = (rf_prob + et_prob + gb_prob) / 3
ensemble_pred_avg = np.argmax(ensemble_prob_avg, axis=1)
print(f"软投票(平均)准确率: {accuracy_score(y_train, ensemble_pred_avg):.4f}")

# 方法2: 加权投票（基于OOB和训练准确率）
rf_score = rf_model.oob_score_
et_score = accuracy_score(y_train, et_pred)
gb_score = accuracy_score(y_train, gb_pred)

weights = [rf_score, et_score, gb_score]
weights = [w / sum(weights) for w in weights]
print(f"投票权重: RF={weights[0]:.3f}, ET={weights[1]:.3f}, GB={weights[2]:.3f}")

ensemble_prob_weighted = weights[0] * rf_prob + weights[1] * et_prob + weights[2] * gb_prob
ensemble_pred_weighted = np.argmax(ensemble_prob_weighted, axis=1)
print(f"加权投票准确率: {accuracy_score(y_train, ensemble_pred_weighted):.4f}")

# 方法3: 多数投票（硬投票）
ensemble_pred_hard = []
for i in range(len(X_train)):
    votes = [rf_pred[i], et_pred[i], gb_pred[i]]
    ensemble_pred_hard.append(max(set(votes), key=votes.count))
print(f"硬投票准确率: {accuracy_score(y_train, ensemble_pred_hard):.4f}")

print("\n第7步: 对测试集进行预测")

# 获取测试集概率预测
rf_test_prob = rf_model.predict_proba(X_test)
et_test_prob = et_model.predict_proba(X_test)
gb_test_prob = gb_model.predict_proba(X_test)

# 使用加权投票
ensemble_test_prob = weights[0] * rf_test_prob + weights[1] * et_test_prob + weights[2] * gb_test_prob
final_predictions = np.argmax(ensemble_test_prob, axis=1)

print("\n第8步: 创建提交文件")
submission = pd.DataFrame({
    'ImageId': range(1, len(final_predictions) + 1),
    'Label': final_predictions
})

print(f"提交文件形状: {submission.shape}")
print(f"预测标签分布:")
print(submission['Label'].value_counts().sort_index())

submission.to_csv('submission_ultra_optimized.csv', index=False)
print("\n提交文件已保存为: submission_ultra_optimized.csv")

print("\n提交文件前10行:")
print(submission.head(10))

print(f"\n提交文件行数: {len(submission)}")
print(f"期望行数: 28000")
print(f"匹配: {'OK' if len(submission) == 28000 else 'ERROR'}")

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
