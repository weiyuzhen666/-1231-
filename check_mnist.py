import pandas as pd

test = pd.read_csv('test.csv')
sample = pd.read_csv('sample_submission.csv')

print(f"test.csv 行数: {len(test)}")
print(f"sample_submission.csv 行数: {len(sample)}")
print(f"\ntest.csv 列数: {len(test.columns)}")
print(f"sample_submission.csv 列数: {len(sample.columns)}")

print("\ntest.csv 前5行列名:")
print(list(test.columns)[:10])
print("...")
print(list(test.columns)[-5:])

print("\nsample_submission.csv 前5行:")
print(sample.head())
