# 手写数字识别系统

基于PyTorch的MNIST手写数字识别Web应用。

## 🎯 项目简介

本项目实现了一个基于深度学习的手写数字识别系统，支持：
- 画布实时书写识别
- 图片上传识别
- 概率分布可视化
- 识别历史记录

## 📁 项目结构

```
├── my_mnist/              # 核心模块包
│   ├── __init__.py        # 包初始化
│   ├── model.py           # CNN模型定义
│   ├── preprocess.py      # 图像预处理
│   ├── inference.py       # 推理逻辑
│   └── train.py           # 模型训练
├── templates/
│   └── index.html         # Web前端页面
├── app.py                 # Flask Web服务器
├── requirements.txt       # 依赖列表
└── README.md              # 项目说明
```

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动应用

```bash
python app.py
```

访问 http://localhost:5000 即可使用。

## 🛠️ 技术栈

- **框架**: Flask 2.0+
- **模型**: PyTorch 2.0+
- **前端**: HTML5 Canvas + JavaScript
- **样式**: CSS3 (动画、渐变)

## 📊 模型性能

- **训练准确率**: 99.37%
- **模型类型**: EnhancedCNN (3层卷积 + 2层全连接)
- **参数数量**: 约1.5M

## 🎮 使用说明

1. 在画布上用鼠标书写数字（0-9）
2. 点击「识别数字」按钮查看结果
3. 点击「上传图片」按钮上传手写数字图片
4. 点击「清空画布」重新书写

## 📝 开发

### 训练模型

```bash
python -m my_mnist.train --epochs 10
```

### 项目配置

- `app.py`: Web服务器配置
- `my_mnist/model.py`: 模型架构定义
- `my_mnist/preprocess.py`: 图像预处理逻辑
- `templates/index.html`: 前端页面

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交Issue和Pull Request！
