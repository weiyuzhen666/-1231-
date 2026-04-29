"""
手写数字识别系统完整实现
基于PyTorch的CNN模型实现MNIST手写数字识别
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np

class MNISTClassifier:
    def __init__(self):
        """初始化分类器"""
        self.device = torch.device('cpu')
        self.model = None
        self.optimizer = None
        self.criterion = None
        
    def load_data(self, train_path='train.csv', test_path='test.csv'):
        """
        步骤一：加载数据
        从CSV文件中加载训练集和测试集
        """
        print("=" * 60)
        print("步骤一：加载数据")
        print("=" * 60)
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        
        print("训练集形状:", train_df.shape)
        print("测试集形状:", test_df.shape)
        
        self.y_train = train_df['label'].values
        self.X_train = train_df.drop('label', axis=1).values
        self.X_test = test_df.values
        
        print("标签分布:")
        unique, counts = np.unique(self.y_train, return_counts=True)
        for u, c in zip(unique, counts):
            print("  数字", u, ":", c, "个样本")
        
        return self
    
    def preprocess_data(self):
        """
        步骤二：数据预处理
        归一化、转换为张量
        """
        print("\n" + "=" * 60)
        print("步骤二：数据预处理")
        print("=" * 60)
        
        print("1. 归一化处理...")
        self.X_train = self.X_train.astype(np.float32) / 255.0
        self.X_test = self.X_test.astype(np.float32) / 255.0
        
        print("归一化后像素值范围: [", self.X_train.min(), ",", self.X_train.max(), "]")
        
        print("\n2. 转换为张量...")
        self.X_train = torch.from_numpy(self.X_train).to(self.device)
        self.y_train = torch.from_numpy(self.y_train).long().to(self.device)
        self.X_test = torch.from_numpy(self.X_test).to(self.device)
        
        print("训练数据形状:", self.X_train.shape)
        print("测试数据形状:", self.X_test.shape)
        
        return self
    
    def build_model(self):
        """
        步骤三：构建CNN模型
        卷积层 -> 池化层 -> 全连接层
        """
        print("\n" + "=" * 60)
        print("步骤三：构建CNN模型")
        print("=" * 60)
        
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
        
        self.model = CNN().to(self.device)
        print(self.model)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        print("\n模型参数总数:", total_params)
        
        return self
    
    def train_model(self, epochs=10, batch_size=64, lr=0.001):
        """
        步骤四：训练模型
        使用Adam优化器，交叉熵损失函数
        """
        print("\n" + "=" * 60)
        print("步骤四：训练模型")
        print("=" * 60)
        
        train_dataset = TensorDataset(self.X_train, self.y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        self.train_history = {'loss': [], 'accuracy': []}
        
        print("训练参数: epochs=", epochs, ", batch_size=", batch_size, ", lr=", lr)
        print("-" * 60)
        
        for epoch in range(1, epochs + 1):
            self.model.train()
            total_loss = 0
            correct = 0
            total = 0
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
                
                if batch_idx % 200 == 0:
                    print("Epoch", epoch, "[", batch_idx * len(data), "/", len(train_loader.dataset), 
                          "(", int(100. * batch_idx / len(train_loader)), "%)] Loss:", loss.item())
            
            avg_loss = total_loss / len(train_loader)
            accuracy = 100. * correct / total
            
            self.train_history['loss'].append(avg_loss)
            self.train_history['accuracy'].append(accuracy)
            
            print("Epoch", epoch, "完成 - 损失:", avg_loss, ", 准确率:", accuracy, "%")
            print("-" * 60)
        
        return self
    
    def evaluate_model(self):
        """
        步骤五：评估模型
        在训练集上评估模型性能
        """
        print("\n" + "=" * 60)
        print("步骤五：评估模型")
        print("=" * 60)
        
        self.model.eval()
        with torch.no_grad():
            output = self.model(self.X_train)
            pred = output.argmax(dim=1)
            correct = pred.eq(self.y_train).sum().item()
            accuracy = 100. * correct / len(self.y_train)
        
        print("训练集准确率:", accuracy, "%")
        print("正确预测:", correct, "/", len(self.y_train))
        
        return accuracy
    
    def predict(self):
        """
        步骤六：预测测试集
        对测试集进行预测
        """
        print("\n" + "=" * 60)
        print("步骤六：预测测试集")
        print("=" * 60)
        
        self.model.eval()
        predictions = []
        
        batch_size = 1000
        with torch.no_grad():
            for i in range(0, len(self.X_test), batch_size):
                batch = self.X_test[i:i+batch_size]
                output = self.model(batch)
                pred = output.argmax(dim=1)
                predictions.extend(pred.cpu().numpy())
                print("已预测:", min(i+batch_size, len(self.X_test)), "/", len(self.X_test))
        
        self.predictions = np.array(predictions)
        print("\n预测完成！共预测", len(self.predictions), "个样本")
        
        print("\n预测标签分布:")
        unique, counts = np.unique(self.predictions, return_counts=True)
        for u, c in zip(unique, counts):
            print("  数字", u, ":", c, "个")
        
        return self
    
    def save_submission(self, filename='submission.csv'):
        """
        步骤七：保存提交文件
        生成符合比赛要求的CSV文件
        """
        print("\n" + "=" * 60)
        print("步骤七：保存提交文件")
        print("=" * 60)
        
        submission = pd.DataFrame({
            'ImageId': range(1, len(self.predictions) + 1),
            'Label': self.predictions
        })
        
        submission.to_csv(filename, index=False)
        print("提交文件已保存为:", filename)
        print("文件形状:", submission.shape)
        print("前10行数据:")
        print(submission.head(10))
        
        return self

def main():
    """主函数：完整运行手写数字识别系统"""
    print("手写数字识别系统启动")
    print("=" * 60)
    
    classifier = MNISTClassifier()
    
    classifier.load_data() \
             .preprocess_data() \
             .build_model() \
             .train_model(epochs=10) \
             .evaluate_model() \
             .predict() \
             .save_submission('submission_complete.csv')
    
    print("\n" + "=" * 60)
    print("手写数字识别系统运行完成！")
    print("=" * 60)

if __name__ == '__main__':
    main()
