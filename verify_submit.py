import pandas as pd

submission = pd.read_csv('submission.csv')
sample = pd.read_csv('sample_submission.csv')

print("提交文件验证")
print("=" * 50)
print(f"提交文件形状: {submission.shape}")
print(f"期望文件形状: {sample.shape}")
print(f"形状匹配: {'OK' if submission.shape == sample.shape else 'ERROR'}")

print(f"\n列名: {list(submission.columns)}")
print(f"期望列名: {list(sample.columns)}")
print(f"列名匹配: {'OK' if list(submission.columns) == list(sample.columns) else 'ERROR'}")

print(f"\nImageId范围: [{submission['ImageId'].min()}, {submission['ImageId'].max()}]")
print(f"期望ImageId范围: [{sample['ImageId'].min()}, {sample['ImageId'].max()}]")

print(f"\nLabel范围: [{submission['Label'].min()}, {submission['Label'].max()}]")
print(f"期望Label范围: [0, 9]")

print("\n前10行预测:")
print(submission.head(10))

print("\n后10行预测:")
print(submission.tail(10))

print("\n标签分布:")
print(submission['Label'].value_counts().sort_index())
