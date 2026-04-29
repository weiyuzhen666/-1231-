"""
手写数字识别系统 - 最终运行版本
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np

print("=" * 60)
print("手写数字识别系统")
print("=" * 60)

print("\n步骤1: 加载数据")
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')

y_train = train_df['label'].values
X_train = train_df.drop('label', axis=1).values
X_test = test_df.values

print("训练集:", X_train.shape)
print("测试集:", X_test.shape)

print("\n步骤2: 数据预处理")
X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

X_train = torch.from_numpy(X_train)
y_train = torch.from_numpy(y_train).long()
X_test = torch.from_numpy(X_test)

print("\n步骤3: 构建CNN模型")

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = x.view(-1, 1, 28, 28)
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128 * 3 * 3)
        x = self.dropout(x)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = CNN()
print(model)

print("\n步骤4: 训练模型")
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(1, 11):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for data, target in train_loader:
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    accuracy = 100. * correct / total
    print("Epoch", epoch, "- 损失:", round(total_loss/len(train_loader), 4), 
          "- 准确率:", round(accuracy, 2), "%")

print("\n步骤5: 预测测试集")
model.eval()
predictions = []

with torch.no_grad():
    for i in range(0, len(X_test), 1000):
        batch = X_test[i:i+1000]
        output = model(batch)
        pred = output.argmax(dim=1)
        predictions.extend(pred.numpy())
        print("已预测:", min(i+1000, len(X_test)), "/", len(X_test))

print("\n步骤6: 保存提交文件")
submission = pd.DataFrame({
    'ImageId': range(1, len(predictions) + 1),
    'Label': predictions
})

submission.to_csv('submission_final_cnn.csv', index=False)
print("提交文件已保存: submission_final_cnn.csv")
print("文件形状:", submission.shape)

print("\n" + "=" * 60)
print("完成！")
print("=" * 60)
