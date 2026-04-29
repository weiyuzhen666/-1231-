import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

print("=" * 60)
print("手写数字识别 - 高级CNN模型")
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

# 数据预处理
X_train = X_train.reshape(-1, 28, 28, 1).astype(np.float32) / 255.0
X_test = X_test.reshape(-1, 28, 28, 1).astype(np.float32) / 255.0

# 转换为PyTorch格式
X_train = np.transpose(X_train, (0, 3, 1, 2))  # (N, C, H, W)
X_test = np.transpose(X_test, (0, 3, 1, 2))

# 划分验证集
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
)

print(f"训练集: {X_train.shape[0]} 样本")
print(f"验证集: {X_val.shape[0]} 样本")
print(f"测试集: {X_test.shape[0]} 样本")

# 创建数据集
train_tensor = torch.from_numpy(X_train)
train_labels = torch.from_numpy(y_train).long()
val_tensor = torch.from_numpy(X_val)
val_labels = torch.from_numpy(y_val).long()
test_tensor = torch.from_numpy(X_test)

train_dataset = TensorDataset(train_tensor, train_labels)
val_dataset = TensorDataset(val_tensor, val_labels)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=1000, shuffle=False)

print("\n第2步: 构建高级CNN模型")

class AdvancedCNN(nn.Module):
    def __init__(self):
        super(AdvancedCNN, self).__init__()
        # 第一层卷积
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        # 第二层卷积
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        # 第三层卷积
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        # 第四层卷积
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        # 丢弃层
        self.dropout = nn.Dropout(0.5)
        # 全连接层
        self.fc1 = nn.Linear(256 * 3 * 3, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        # 第一层
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # 第二层
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        # 第三层
        x = F.relu(self.bn3(self.conv3(x)))
        # 第四层
        x = F.relu(self.bn4(self.conv4(x)))
        # 池化
        x = self.pool(x)
        # 展平
        x = x.view(-1, 256 * 3 * 3)
        # 全连接层
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)

model = AdvancedCNN().to(device)
print(model)

print("\n第3步: 定义优化器和损失函数")
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
# 学习率调度器
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3, verbose=True
)

print("\n第4步: 训练模型")

best_val_accuracy = 0
best_model_state = None
early_stop_patience = 10
patience_counter = 0

for epoch in range(1, 51):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
        
        if batch_idx % 300 == 0:
            print(f"Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} "
                  f"({100. * batch_idx / len(train_loader):.0f}%)] Loss: {loss.item():.4f}")
    
    # 验证
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            val_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            val_correct += pred.eq(target).sum().item()
            val_total += target.size(0)
    
    train_loss = total_loss / len(train_loader)
    train_accuracy = 100. * correct / total
    val_loss = val_loss / len(val_loader)
    val_accuracy = 100. * val_correct / val_total
    
    print(f"Epoch {epoch} 完成 - 训练损失: {train_loss:.4f}, 训练准确率: {train_accuracy:.2f}% "
          f"验证损失: {val_loss:.4f}, 验证准确率: {val_accuracy:.2f}%")
    
    # 学习率调度
    scheduler.step(val_loss)
    
    # 保存最佳模型
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_model_state = model.state_dict()
        patience_counter = 0
        print(f"✓ 保存新的最佳模型 (验证准确率: {best_val_accuracy:.2f}%)")
    else:
        patience_counter += 1
        if patience_counter >= nearly_stop_patience:
            print("早停: 验证准确率不再提高")
            break

print(f"\n训练完成！最佳验证准确率: {best_val_accuracy:.2f}%")

print("\n第5步: 加载最佳模型")
model.load_state_dict(best_model_state)

print("\n第6步: 对测试集进行预测")
model.eval()
predictions = []
batch_size = 1000

with torch.no_grad():
    for i in range(0, len(test_tensor), batch_size):
        batch = test_tensor[i:i+batch_size].to(device)
        output = model(batch)
        pred = output.argmax(dim=1)
        predictions.extend(pred.cpu().numpy())
        print(f"已预测: {min(i+batch_size, len(test_tensor))}/{len(test_tensor)}")

print("\n第7步: 创建提交文件")
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions) + 1),
    'Label': predictions
})

print(f"提交文件形状: {submission.shape}")
print(f"预测标签分布:")
print(submission['Label'].value_counts().sort_index())

submission.to_csv('submission_cnn_advanced.csv', index=False)
print("\n提交文件已保存为: submission_cnn_advanced.csv")

print("\n提交文件前10行:")
print(submission.head(10))

print(f"\n提交文件行数: {len(submission)}")
print(f"期望行数: 28000")
print(f"匹配: {'OK' if len(submission) == 28000 else 'ERROR'}")

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
