import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import sys

# 解决Windows终端输出中文乱码问题
try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass # Python版本较低可能不支持reconfigure

# ======================================================================================
#                                     配置部分
# ======================================================================================

# 1. 设置随机种子
# 作用：确保每次运行代码时，随机数生成的结果是一样的。
# 这样可以保证实验结果可复现，方便调试。
torch.manual_seed(42)
np.random.seed(42)

# 2. 路径配置
# 获取当前脚本所在的目录，确保无论在哪里运行脚本，都能找到数据文件
current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(current_dir, "实例作业2-待处理输出.xlsx")

# 3. 超参数 (Hyperparameters)
# 这些是控制模型训练过程的关键参数
BATCH_SIZE = 32       # 批大小：一次训练模型看多少条数据。太小训练慢，太大显存可能不够。
LEARNING_RATE = 0.001 # 学习率：控制模型参数更新的步长。太大容易震荡，太小收敛慢。
EPOCHS = 100          # 轮数：整个数据集被模型训练多少次。
HIDDEN_SIZE = 64      # 隐藏层神经元数量：决定了模型的容量（复杂度）。

# ======================================================================================
#                                   1. 数据准备
# ======================================================================================

def load_and_process_data(file_path):
    """
    读取Excel文件，生成分类标签，并提取特征。
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件未找到: {file_path}")
    
    print(f"[INFO] 正在加载数据: {file_path}...")
    df = pd.read_excel(file_path)
    
    # 检查是否包含所有必要的列 (X1-X8 以及 Y1, Y2)
    required_cols = [f'X{i}' for i in range(1, 9)] + ['Y1', 'Y2']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"数据缺少必要的列。需要: {required_cols}")
    
    # --- 核心逻辑：生成分类标签 ---
    # 题目要求：比较加热负荷(Y1)和制冷负荷(Y2)
    # 如果 Y1 < Y2，说明制冷需求更大，标记为 1
    # 如果 Y1 >= Y2，说明加热需求更大，标记为 0
    df['label'] = (df['Y1'] < df['Y2']).astype(int)
    
    print("[INFO] 标签分布情况 (0=偏加热, 1=偏制冷):")
    print(df['label'].value_counts())
    
    # 提取特征 (X1-X8) 和 标签 (label)
    # .values 将 pandas DataFrame 转换为 numpy 数组，方便后续处理
    X = df[[f'X{i}' for i in range(1, 9)]].values
    y = df['label'].values
    
    return X, y

class BuildingDataset(Dataset):
    """
    自定义 PyTorch 数据集类。
    PyTorch 需要通过 Dataset 类来管理数据，以便 DataLoader 可以按批次读取。
    """
    def __init__(self, X, y):
        # 将 numpy 数组转换为 PyTorch 的 Tensor (张量)
        # FloatTensor 用于浮点数特征，LongTensor 用于整数标签
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)
        
    def __len__(self):
        # 返回数据集的总样本数
        return len(self.X)
    
    def __getitem__(self, idx):
        # 根据索引 idx 返回一条样本 (特征, 标签)
        return self.X[idx], self.y[idx]

# ======================================================================================
#                                   2. 模型定义
# ======================================================================================

class BuildingClassifier(nn.Module):
    """
    定义一个简单的全连接神经网络 (MLP)。
    结构：输入层 -> 隐藏层1 -> ReLU -> 隐藏层2 -> ReLU -> 输出层
    """
    def __init__(self, input_size, hidden_size, num_classes):
        super(BuildingClassifier, self).__init__()
        # 第一层：将输入特征 (8维) 映射到 隐藏层空间 (64维)
        self.layer1 = nn.Linear(input_size, hidden_size)
        # 激活函数：引入非线性，让模型能拟合复杂关系
        self.relu = nn.ReLU()
        # 第二层：隐藏层内部变换 (64维 -> 64维)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        # 第三层：输出层 (64维 -> 2维)，对应两个类别 (0和1) 的得分
        self.layer3 = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        """
        前向传播：数据从输入到输出的流动过程
        """
        out = self.layer1(x)
        out = self.relu(out)
        out = self.layer2(out)
        out = self.relu(out)
        out = self.layer3(out)
        return out

# ======================================================================================
#                                   3. 训练与评估
# ======================================================================================

def train_model():
    # --- 1. 加载数据 ---
    X, y = load_and_process_data(DATA_PATH)
    
    # --- 2. 划分数据集 (80% 训练, 20% 测试) ---
    # 打乱数据索引
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    split_idx = int(len(X) * 0.8) # 计算分割点
    
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]
    
    # 根据索引切分数据
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    # --- 3. 数据标准化 (Standardization) ---
    # 神经网络对数据尺度敏感，标准化可以让训练更稳定、收敛更快。
    # 公式：(x - mean) / std
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    
    # 防止除以0 (虽然本数据集中不太可能出现方差为0的特征，但为了健壮性加上)
    std[std == 0] = 1.0
    
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std # 注意：测试集必须使用训练集的均值和方差进行标准化
    
    # --- 4. 创建 DataLoader ---
    # DataLoader 负责批量加载数据，shuffle=True 表示每个 epoch 打乱数据
    train_dataset = BuildingDataset(X_train, y_train)
    test_dataset = BuildingDataset(X_test, y_test)
    
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # --- 5. 初始化模型、损失函数和优化器 ---
    model = BuildingClassifier(input_size=8, hidden_size=HIDDEN_SIZE, num_classes=2)
    
    # 交叉熵损失函数 (CrossEntropyLoss)：用于分类任务，衡量预测概率分布与真实标签的差异
    criterion = nn.CrossEntropyLoss()
    
    # Adam 优化器：一种自适应学习率的优化算法，通常比 SGD 收敛更快
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"[INFO] 开始训练，共 {EPOCHS} 轮...")
    
    # --- 6. 训练循环 (Training Loop) ---
    for epoch in range(EPOCHS):
        model.train() # 设置为训练模式 (启用 Dropout 等，虽然这里没用到)
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            # 1. 前向传播：计算模型输出
            outputs = model(inputs)
            
            # 2. 计算损失：比较输出和真实标签
            loss = criterion(outputs, labels)
            
            # 3. 反向传播与优化
            optimizer.zero_grad() # 清空上一步的梯度
            loss.backward()       # 计算当前梯度
            optimizer.step()      # 更新模型参数
            
            # 统计数据
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1) # 获取概率最大的类别
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        # 每 10 轮打印一次训练状态
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(train_loader):.4f}, Accuracy: {100 * correct / total:.2f}%')

    # --- 7. 测试评估 (Evaluation) ---
    print("[INFO] 正在测试集上评估模型...")
    model.eval() # 设置为评估模式 (关闭 Dropout 等)
    with torch.no_grad(): # 关闭梯度计算，节省内存和计算资源
        correct = 0
        total = 0
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        print(f'测试集准确率 (Test Accuracy): {100 * correct / total:.2f}%')

if __name__ == "__main__":
    try:
        train_model()
    except Exception as e:
        print(f"[ERROR] 程序运行出错: {e}")
        import traceback
        traceback.print_exc()
