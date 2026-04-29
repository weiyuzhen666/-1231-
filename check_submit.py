import pandas as pd

files = ['submit.csv', 'submit_rf.csv', 'submit_gbdt.csv', 'submit_gbdt_optimized.csv',
         'submit_hybrid.csv', 'submit_improved.csv', 'submit_gbdt_tuned.csv',
         'submit_fast_ensemble.csv', 'submit_ensemble_final.csv']

for file in files:
    try:
        df = pd.read_csv(file)
        print(f"{file}: {len(df)} 行")
    except FileNotFoundError:
        print(f"{file}: 文件不存在")
    except Exception as e:
        print(f"{file}: 错误 - {e}")
