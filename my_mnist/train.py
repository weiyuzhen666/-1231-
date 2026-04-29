"""
模型训练模块
提供完整的训练流程和工具函数
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .model import EnhancedCNN


def load_data(train_path: str = "train.csv") -> tuple:
    """
    加载训练数据
    
    Args:
        train_path: 训练数据CSV文件路径
        
    Returns:
        (X_train, y_train): 特征和标签
    """
    df = pd.read_csv(train_path)
    y_train = df['label'].values
    X_train = df.drop('label', axis=1).values
    
    # 归一化并转换为张量
    X_train = X_train.astype('float32') / 255.0
    X_train = X_train.reshape(-1, 1, 28, 28)
    
    X_train = torch.tensor(X_train)
    y_train = torch.tensor(y_train, dtype=torch.long)
    
    return X_train, y_train


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epochs: int = 10,
    save_path: str = "cnn_best_model.pth"
) -> None:
    """
    训练模型
    
    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 训练设备
        epochs: 训练轮数
        save_path: 模型保存路径
    """
    best_accuracy = 0.0
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        print(f"\nEpoch {epoch}/{epochs}")
        progress_bar = tqdm(train_loader, desc="训练中")
        
        for data, target in progress_bar:
            data, target = data.to(device), target.to(device)
            
            # 前向传播
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计损失和准确率
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
            
            # 更新进度条
            accuracy = 100. * correct / total
            progress_bar.set_postfix({
                "Loss": f"{total_loss/len(train_loader):.4f}",
                "Acc": f"{accuracy:.2f}%"
            })
        
        # 计算平均损失和准确率
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        print(f"Epoch {epoch} - 损失: {avg_loss:.4f}, 准确率: {accuracy:.2f}%")
        
        # 保存最佳模型
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), save_path)
            print(f"保存最佳模型 (准确率: {accuracy:.2f}%)")
    
    print(f"\n训练完成！最佳准确率: {best_accuracy:.2f}%")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="训练MNIST手写数字识别模型")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.001, help="学习率")
    parser.add_argument("--save_path", type=str, default="cnn_best_model.pth", help="模型保存路径")
    args = parser.parse_args()
    
    # 加载数据
    print("加载数据...")
    X_train, y_train = load_data()
    
    # 创建数据加载器
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建模型
    model = EnhancedCNN().to(device)
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 训练模型
    train_model(
        model=model,
        train_loader=train_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        save_path=args.save_path
    )


if __name__ == "__main__":
    main()
