import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import copy


# ==========================================
# 1. 数据加载与预处理
# ==========================================
def get_dataloaders(batch_size=16):
    """加载糖尿病数据集，划分训练集、验证集和测试集，并返回 DataLoaders"""
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target

    # 第一次划分：按 4:1 划分出临时训练集和测试集
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 第二次划分：从临时训练集中按 4:1 划分出最终的训练集和验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42
    )

    # 转换为 PyTorch 的 Tensor
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    # 创建 DataLoader
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(X_test_t, y_test_t), batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader


# ==========================================
# 2. 模型构建
# ==========================================
class FNNRegression(nn.Module):
    def __init__(self, input_dim=10, hidden_layers=[64, 32], activation_fn=nn.ReLU):
        """
        初始化前馈神经网络 (Feedforward Neural Network)

        参数说明:
        - input_dim: 输入层的维度。由于糖尿病数据集有10个特征，所以这里是10。
        - hidden_layers: 隐藏层的结构字典。例如 [64, 32] 表示有两层隐藏层，第一层64个神经元，第二层32个神经元。
        - activation_fn: 激活函数。用于在神经元之间引入“非线性”。如果没有它，无论多少层网络，数学上都等价于一层简单的线性回归。
        """
        super(FNNRegression, self).__init__()
        layers = []
        current_dim = input_dim

        # ---------------------------------------------------------
        # 【模型结构搭建 - 隐藏层】
        # ---------------------------------------------------------
        # 动态遍历 hidden_layers 列表，一层一层地把网络搭起来
        for hidden_dim in hidden_layers:
            # 1. 添加线性层 (全连接层 / 稠密层)
            # nn.Linear 负责执行核心的线性变换：y = Wx + b (W是权重矩阵，b是偏置项)
            layers.append(nn.Linear(current_dim, hidden_dim))

            # 2. 添加激活函数层 (Activation Function)
            # 常见的如 ReLU (小于0的数变0，大于0的数不变)。
            # 它的作用是打破纯线性关系，让模型能够拟合复杂的现实数据曲线。
            layers.append(activation_fn())

            # 更新当前维度，作为下一层的输入维度
            current_dim = hidden_dim

        # ---------------------------------------------------------
        # 【模型结构搭建 - 输出层】
        # ---------------------------------------------------------
        # 回归任务的最终目的：输出一个具体的连续数值（疾病进展指标）。
        # 所以最后一层 nn.Linear 的输出维度必须是 1。
        # 注意：回归任务的输出层通常【不需要】再加激活函数（除非你要限制输出范围，比如预测概率用Sigmoid）。
        layers.append(nn.Linear(current_dim, 1))

        # nn.Sequential 是一个容器，它会将上面列表里的层按顺序打包成一个完整的神经网络模型。
        # 当数据 x 输入时，会严格按照 layers 列表里的顺序一步步往后计算。
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ==========================================
# 3. 核心训练函数
# ==========================================
def train_model(
    model,
    train_loader,
    val_loader,
    learning_rate=0.001,
    epochs=100,
    optimizer_type="adam",
    verbose=False,
):
    """
    训练模型并返回 Loss 历史记录
    :param optimizer_type: 字符串，'adam' 或 'sgd'
    """
    criterion = nn.MSELoss()

    # ---------------------------------------------------------
    # 【根据传入的参数选择优化器】
    # ---------------------------------------------------------
    if optimizer_type.lower() == "adam":
        # Adam：自适应学习率优化器，通常收敛更快，是目前的默认首选
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    elif optimizer_type.lower() == "sgd":
        # SGD：随机梯度下降。
        # 提示：纯 SGD 容易卡在局部最优或震荡，通常我们会加上 momentum (动量) 参数来加速收敛
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    else:
        raise ValueError("不支持的优化器类型！请填入 'adam' 或 'sgd'。")

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_model_weights = None

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        running_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * X_batch.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        # 验证阶段
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                running_val_loss += loss.item() * X_batch.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)

        if verbose and (epoch + 1) % 20 == 0:
            print(
                f"  Epoch [{epoch+1}/{epochs}] | Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}"
            )

        # 保存最佳模型
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_weights)
    return train_losses, val_losses


# ==========================================
# 4. 实验对比函数
# ==========================================
def experiment_depth(train_loader, val_loader):
    print("\n[开始实验一] 探究网络深度的影响...")
    depth_configs = {
        "Shallow (1 layer)": [64],
        "Medium (2 layers)": [64, 32],
        "Deep (3 layers)": [64, 32, 16],
    }

    plt.figure(figsize=(10, 6))
    for name, hidden_layers in depth_configs.items():
        print(f"-> 正在训练: {name}")
        model = FNNRegression(hidden_layers=hidden_layers, activation_fn=nn.ReLU)
        _, val_losses = train_model(
            model, train_loader, val_loader, learning_rate=0.001, epochs=100
        )
        plt.plot(val_losses, label=f"{name} Val Loss")

    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.title("Experiment 1: Impact of Network Depth on Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


def experiment_lr(train_loader, val_loader):
    print("\n[开始实验二] 探究学习率的影响...")
    learning_rates = [0.1, 0.01, 0.001, 0.0001]

    plt.figure(figsize=(10, 6))
    for lr in learning_rates:
        print(f"-> 正在训练，学习率 LR = {lr}")
        model = FNNRegression(hidden_layers=[64, 32], activation_fn=nn.ReLU)
        train_losses, _ = train_model(
            model, train_loader, val_loader, learning_rate=lr, epochs=100
        )
        plt.plot(train_losses, label=f"LR={lr} Train Loss")

    plt.ylim(0, 10000)  # 限制Y轴防止0.1的loss过大影响整体比例
    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.title("Experiment 2: Impact of Learning Rate on Training Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


def experiment_activation(train_loader, val_loader):
    print("\n[开始实验三] 探究激活函数的影响...")
    activation_funcs = {
        "Sigmoid": nn.Sigmoid,
        "Tanh": nn.Tanh,
        "ReLU": nn.ReLU,
        "LeakyReLU": nn.LeakyReLU,
        "Swish (SiLU)": nn.SiLU,
    }

    plt.figure(figsize=(10, 6))
    for name, act_fn in activation_funcs.items():
        print(f"-> 正在训练，激活函数: {name}")
        model = FNNRegression(hidden_layers=[64, 32], activation_fn=act_fn)
        _, val_losses = train_model(
            model, train_loader, val_loader, learning_rate=0.001, epochs=100
        )
        plt.plot(val_losses, label=f"{name} Val Loss")

    plt.xlabel("Epochs")
    plt.ylabel("MSE Loss")
    plt.title("Experiment 3: Impact of Activation Functions on Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


# ==========================================
# 5. 主程序入口
# ==========================================
if __name__ == "__main__":
    print("=" * 40)
    print(" 糖尿病数据集 FNN 回归实验自动运行脚本")
    print("=" * 40)

    # 获取数据
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=16)
    print("数据加载与划分完成！\n")

    # 依次执行三个实验
    # 提示：每次执行完一个实验，会弹出一张图表。
    #      你必须关闭那个图表窗口，程序才会继续往下跑下一个实验！
    experiment_depth(train_loader, val_loader)
    experiment_lr(train_loader, val_loader)
    experiment_activation(train_loader, val_loader)

    print("\n所有实验均已完成！")
