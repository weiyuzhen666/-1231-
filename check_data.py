import pandas as pd

# 检查文件
sample = pd.read_csv('sample_submission.csv')
test = pd.read_csv('test.csv')

print(f"sample_submission.csv: {len(sample)} 行")
print(f"test.csv: {len(test)} 行")
print(f"\nsample_submission.csv 列名: {list(sample.columns)}")
print(f"test.csv 列名: {list(test.columns)}")

print("\n手写数字识别比赛 - 需要提交28000行")
