import pandas as pd
import glob

print("检查所有提交文件的行数：\n")

for file in sorted(glob.glob('submit*.csv')):
    try:
        df = pd.read_csv(file)
        lines = len(df)
        print(f"{file}: {lines} 行")
    except Exception as e:
        print(f"{file}: 读取错误 - {e}")

print("\n找到28000行的文件：")
for file in sorted(glob.glob('submit*.csv')):
    try:
        df = pd.read_csv(file)
        lines = len(df)
        if lines == 28000:
            print(f"  ✓ {file}")
    except:
        pass
