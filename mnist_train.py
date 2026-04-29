import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("手写数字识别 - MNIST项目")
print("=" * 60)

# 检查PyTorch版本和CUDA
print(f"\nPyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 1. 数据加载与预处理
print("\n" + "=" * 60)
print("第1步: 数据加载与预处理")
print("=" * 60)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

print(f"训练集样本数: {len(train_dataset)}")
print(f"测试集样本数: {len(test_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

# 2. 构建神经网络模型
print("\n" + "=" * 60)
print("第2步: 构建神经网络模型")
print("=" * 60)

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.dropout1 = nn.Dropout2d(0.25)
        self.dropout2 = nn.Dropout2d(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output

model = Net().to(device)
print(model)

# 3. 定义损失函数和优化器
print("\n" + "=" * 60)
print("第3步: 定义损失函数和优化器")
print("=" * 60)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
print(f"损失函数: CrossEntropyLoss")
print(f"优化器: Adam (lr=0.001)")

# 4. 训练模型
print("\n" + "=" * 60)
print("第4步: 训练模型")
print("=" * 60)

def train(epoch):
    model.train()
    correct = 0
    total = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)
        
        if batch_idx % 100 == 0:
            print(f"Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} "
                  f"({100. * batch_idx / len(train_loader):.0f}%)]  Loss: {loss.item():.6f}")
    
    accuracy = 100. * correct / total
    print(f"Epoch {epoch} 训练准确率: {accuracy:.2f}%")
    return accuracy

def test():
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f"\n测试集 - 平均损失: {test_loss:.4f}, 准确率: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n")
    return accuracy

train_accuracies = []
test_accuracies = []

for epoch in range(1, 11):
    train_acc = train(epoch)
    test_acc = test()
    train_accuracies.append(train_acc)
    test_accuracies.append(test_acc)

# 5. 保存模型
print("=" * 60)
print("第5步: 保存模型")
print("=" * 60)
torch.save(model.state_dict(), 'mnist_cnn.pth')
print("模型已保存为: mnist_cnn.pth")

# 6. 可视化结果
print("=" * 60)
print("第6步: 可视化结果")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(range(1, 11), train_accuracies, 'b-', label='训练准确率')
axes[0].plot(range(1, 11), test_accuracies, 'r-', label='测试准确率')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('准确率 (%)')
axes[0].set_title('训练和测试准确率')
axes[0].legend()
axes[0].grid(True)

examples = enumerate(test_loader)
batch_idx, (example_data, example_targets) = next(examples)
with torch.no_grad():
    example_data = example_data.to(device)
    output = model(example_data)
    predictions = output.argmax(dim=1)

axes[1].imshow(example_data[0].cpu().squeeze().numpy(), cmap='gray')
axes[1].set_title(f'预测: {predictions[0].item()}')
axes[1].axis('off')

plt.tight_layout()
plt.savefig('mnist_results.png', dpi=150)
print("可视化结果已保存为: mnist_results.png")
plt.show()

print("\n" + "=" * 60)
print("手写数字识别项目完成！")
print("=" * 60)
