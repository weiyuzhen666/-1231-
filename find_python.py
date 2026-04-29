import sys
import subprocess

print("Python路径:")
print(sys.executable)
print()

print("所有Python路径:")
for p in sys.path[:5]:
    print(f"  {p}")
print()

print("检查torch...")
try:
    import torch
    print(f"✓ torch已安装: {torch.__version__}")
    print(f"✓ CUDA可用: {torch.cuda.is_available()}")
except ImportError as e:
    print(f"✗ torch未安装: {e}")

print("\n查找Python...")
try:
    result = subprocess.run(['where', 'python'], capture_output=True, text=True)
    print(result.stdout)
except:
    pass
