import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

print("=" * 60)
print("手写数字识别 - 简单DNN模型")
print("=" * 60)

print(f"\nPyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

print("\n第1步: 加载数据")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

print(f"训练集: {train_df.shape}")
print(f"测试集: {test_df.shape}")

y_train = train_df['label'].values
X_train = train_df.drop('label', axis=1).values
X_test = test_df.values

print("\n第2步: 数据预处理")
X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

# 转换为PyTorch张量
X_train_tensor = torch.tensor(X_train).to(device)
y_train_tensor = torch.tensor(y_train).long().to(device)
X_test_tensor = torch.tensor(X_test).to(device)

print(f"X_train shape: {X_train_tensor.shape}")
print(f"y_train shape: {y_train_tensor.shape}")
print(f"X_test shape: {X_test_tensor.shape}")

print("\n第3步: 构建简单DNN模型")

class SimpleDNN(nn.Module):
    def __init__(self):
        super(SimpleDNN, self).__init__()
        # 输入层到隐藏层1
        self.fc1 = nn.Linear(784, 128)
        # 隐藏层1到隐藏层2
        self.fc2 = nn.Linear(128, 64)
        # 隐藏层2到输出层
        self.fc3 = nn.Linear(64, 10)
        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = SimpleDNN().to(device)
print(model)

print("\n第4步: 定义优化器和损失函数")
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\n第5步: 训练模型")

epochs = 20
batch_size = 64

for epoch in range(1, epochs + 1):
    # 随机打乱数据
    permutation = torch.randperm(X_train_tensor.size(0))
    
    total_loss = 0
    correct = 0
    total = 0
    
    for i in range(0, X_train_tensor.size(0), batch_size):
        # 获取批次数据
        indices = permutation[i:i+batch_size]
        batch_x = X_train_tensor[indices]
        batch_y = y_train_tensor[indices]
        
        # 前向传播
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算损失和准确率
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()
    
    # 打印每轮训练结果
    avg_loss = total_loss / (X_train_tensor.size(0) // batch_size)
    accuracy = 100 * correct / total
    print(f"Epoch {epoch}/{epochs} - 损失: {avg_loss:.4f}, 准确率: {accuracy:.2f}%")

print("\n第6步: 对测试集进行预测")
model.eval()
predictions = []

with torch.no_grad():
    for i in range(0, X_test_tensor.size(0), batch_size):
        batch_x = X_test_tensor[i:i+batch_size]
        outputs = model(batch_x)
        _, predicted = torch.max(outputs.data, 1)
        predictions.extend(predicted.cpu().numpy())
        print(f"已预测: {min(i+batch_size, X_test_tensor.size(0))}/{X_test_tensor.size(0)}")

print("\n第7步: 创建提交文件")
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions) + 1),
    'Label': predictions
})

print(f"提交文件形状: {submission.shape}")
print(f"预测标签分布:")
print(submission['Label'].value_counts().sort_index())

submission.to_csv('submission_dnn.csv', index=False)
print("\n提交文件已保存为: submission_dnn.csv")

print("\n提交文件前10行:")
print(submission.head(10))

print(f"\n提交文件行数: {len(submission)}")
print(f"期望行数: 28000")
print(f"匹配: {'OK' if len(submission) == 28000 else 'ERROR'}")

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
