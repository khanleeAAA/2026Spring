import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt

# 设置Matplotlib中文字体
# 尝试多个中文字体，确保在不同系统上都能正常显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC', 'Arial Unicode MS']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 加载数据集
diabetes = load_diabetes()
X, y = diabetes.data, diabetes.target

# 划分训练集和测试集 (4:1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 从训练集中划分验证集
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)

# 转换为PyTorch张量
X_train = torch.FloatTensor(X_train)
y_train = torch.FloatTensor(y_train).reshape(-1, 1)
X_val = torch.FloatTensor(X_val)
y_val = torch.FloatTensor(y_val).reshape(-1, 1)
X_test = torch.FloatTensor(X_test)
y_test = torch.FloatTensor(y_test).reshape(-1, 1)

class FNN(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim=1, activation='relu'):
        super(FNN, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # 构建隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(self._get_activation(activation))
            prev_dim = hidden_dim
        
        # 输出层（无激活函数）
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def _get_activation(self, name):
        activations = {
            'relu': nn.ReLU(),
            'sigmoid': nn.Sigmoid(),
            'tanh': nn.Tanh(),
            'leaky_relu': nn.LeakyReLU(),
            'swish': nn.SiLU()  # PyTorch中Swish称为SiLU
        }
        return activations.get(name, nn.ReLU())
    
    def forward(self, x):
        return self.network(x)

# 独立的train_model函数
def train_model(model, X_train, y_train, X_val, y_val, 
                epochs=200, lr=0.001, batch_size=32):
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    
    for epoch in range(epochs):
        # 训练模式
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        
        # 小批量训练
        for i in range(0, len(X_train), batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            n_batches += 1
        
        avg_train_loss = epoch_loss / n_batches
        train_losses.append(avg_train_loss)
        
        # 验证模式
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val)
            val_loss = criterion(val_outputs, y_val).item()
            val_losses.append(val_loss)
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        # 每10个epoch输出一次
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], '
                  f'Train Loss: {avg_train_loss:.4f}, '
                  f'Val Loss: {val_loss:.4f}')
    
    # 恢复最佳模型
    model.load_state_dict(best_model_state)
    return model, train_losses, val_losses, best_val_loss

# 实验配置
hidden_configs = {
    '浅层(1层)': [64],
    '中等(2层)': [64, 32],
    '深层(3层)': [128, 64, 32]
}

results_depth = {}

for name, hidden_dims in hidden_configs.items():
    print(f'\n训练 {name}...')
    model = FNN(input_dim=10, hidden_dims=hidden_dims)
    model, train_losses, val_losses, best_loss = train_model(
        model, X_train, y_train, X_val, y_val
    )
    
    # 测试集评估
    model.eval()
    with torch.no_grad():
        test_loss = nn.MSELoss()(model(X_test), y_test).item()
    
    results_depth[name] = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'test_loss': test_loss
    }

learning_rates = [0.1, 0.01, 0.001, 0.0001]
results_lr = {}

for lr in learning_rates:
    print(f'\n训练 lr={lr}...')
    model = FNN(input_dim=10, hidden_dims=[64, 32])
    model, train_losses, val_losses, best_loss = train_model(
        model, X_train, y_train, X_val, y_val, lr=lr
    )
    
    results_lr[lr] = {
        'train_losses': train_losses,
        'val_losses': val_losses
    }

activations = ['sigmoid', 'tanh', 'relu', 'leaky_relu', 'swish']
results_act = {}

for act in activations:
    print(f'\n训练 activation={act}...')
    model = FNN(input_dim=10, hidden_dims=[64, 32], activation=act)
    model, train_losses, val_losses, best_loss = train_model(
        model, X_train, y_train, X_val, y_val
    )
    
    results_act[act] = {
        'train_losses': train_losses,
        'val_losses': val_losses
    }

def plot_losses(results, title, filename):
    plt.figure(figsize=(10, 6))
    
    for name, data in results.items():
        plt.plot(data['train_losses'], label=f'{name} - Train')
        plt.plot(data['val_losses'], '--', label=f'{name} - Val')
    
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.show()

# 绘制三个实验的图表
plot_losses(results_depth, '网络深度影响', 'depth_comparison.png')
plot_losses(results_lr, '学习率影响', 'lr_comparison.png')
plot_losses(results_act, '激活函数影响', 'activation_comparison.png')