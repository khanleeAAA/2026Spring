import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import matplotlib.pyplot as plt
import copy
import os
from datetime import datetime


# ==========================================
# 0. UTILITY
# ==========================================
def get_save_path():
    base_dir = "/home/khanli/projects/dp_learning/LAB1/FNN/image"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(base_dir, timestamp)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    return save_dir


# ==========================================
# 1. DATALOADING & PREPROCESSING
# ==========================================
def get_dataloaders(batch_size=32):
    """
    - Load data sets
    - Partition train_set validate_set test_set
    - Return DataLoaders
    """
    diabetes = load_diabetes()
    X, y = diabetes.data, diabetes.target

    # first division train&test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # second division train&validate
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.2, random_state=42
    )

    # X : Z-score
    scaler_X = StandardScaler()
    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    X_test = scaler_X.transform(X_test)

    # y : normalize
    scaler_y = MinMaxScaler()
    y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    y_test = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    # MinMaxScaler 要求输入必须是二维矩阵

    # trans to Tensor
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    # build DataLoader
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
# 2. MODEL-BUILDING
# ==========================================
class FNNRegression(nn.Module):
    def __init__(self, input_dim=10, hidden_layers=[64, 32], activation_fn=nn.ReLU):
        """
        - Init Feedforward Neural Network

        - params:
            - input_dim: 输入特征数（糖尿病数据集为10）
            - hidden_layers: 隐藏层数 & 每层神经元个数
            - activation_fn: 激活函数
        """
        super(FNNRegression, self).__init__()
        layers = []
        current_dim = input_dim

        """
        Hidding Layer
        """
        for hidden_dim in hidden_layers:
            # Add Linear Layer (FC)
            # need to know how many come in and how many out
            layers.append(nn.Linear(current_dim, hidden_dim))

            # Add Activation Function Layer
            layers.append(activation_fn())

            # update current dimension
            current_dim = hidden_dim

        """
        Output layer
        """
        layers.append(nn.Linear(current_dim, 1))

        # nn.Sequential : container
        # *layers : unpacking list(layers)
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ==========================================
# 3. MODEL-TRAINING
# ==========================================
def train_model(
    model,
    train_loader,
    val_loader,
    learning_rate=0.001,
    weight_decay=1e-4,
    epochs=100,
    optimizer_type="adam",
    verbose=False,
):
    """
    - Train model
    - Return the record of loss

    - params :
        - optimizer_type: 'adam' or 'sgd' (string)
    """
    criterion = nn.MSELoss()

    if optimizer_type.lower() == "adam":
        # Adam : Momentum + RMSProp
        optimizer = optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
    elif optimizer_type.lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    else:
        raise ValueError("Unsupported optimizer type. Please fill in 'adam' or 'sgd'")

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_model_weights = None

    for epoch in range(epochs):
        """
        train step
        """
        # .train() : trans to Train Mode
        model.train()
        running_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            # Clear the gradient of the previous round
            optimizer.zero_grad()
            # forward propagation
            predictions = model(X_batch)
            # calculate loss
            loss = criterion(predictions, y_batch)
            # backward propagation
            loss.backward()
            # update parameters
            optimizer.step()
            # .item() : trans tensor(with only 1 element) to float
            # loss : mean
            running_train_loss += loss.item() * X_batch.size(0)

        # epoch_train_loss : mean
        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)

        """
        validate step
        """
        # .eval() : trans to Evaluation Mode
        model.eval()
        running_val_loss = 0.0
        # no gradients -- reduce overhead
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

        # save best model
        if epoch_val_loss < best_val_loss:
            # update
            best_val_loss = epoch_val_loss
            best_model_weights = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_weights)
    return train_losses, val_losses


# ==========================================
# 4. PARAMETER EVALUATION
# ==========================================
def finalize_plot(title, filename, save_dir):
    """美化图像并保存"""
    plt.title(title, fontsize=14, pad=15)
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("MSE Loss", fontsize=12)
    plt.ylim(0.02, 0.08)
    # plt.ylim(0, 10000)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()

    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300)
    print(f"-> Plot saved to: {save_path}")
    plt.show()


def experiment_depth(train_loader, val_loader, save_dir):
    print("\n[Experiment 1] Depth Analysis...")
    depth_configs = {
        "Shallow (1)": [64],
        "Medium (2)": [64, 32],
        "Deep (3)": [64, 32, 16],
    }
    plt.figure(figsize=(11, 6))
    colors = ["tab:blue", "tab:orange", "tab:green"]

    for (name, layers), color in zip(depth_configs.items(), colors):
        model = FNNRegression(hidden_layers=layers)
        t_loss, v_loss = train_model(
            model, train_loader, val_loader, weight_decay=1e-2, epochs=80
        )
        plt.plot(t_loss, label=f"{name} Train", linestyle="--", color=color, alpha=0.6)
        plt.plot(v_loss, label=f"{name} Val", linestyle="-", color=color, linewidth=2)

    finalize_plot("Exp 1: Impact of Network Depth", "experiment_1_depth.png", save_dir)


def experiment_lr(train_loader, val_loader, save_dir):
    print("\n[Experiment 2] Learning Rate Analysis...")
    lrs = [0.1, 0.01, 0.001, 0.0001]
    plt.figure(figsize=(11, 6))
    colors = ["tab:pink", "tab:red", "tab:purple", "tab:brown"]

    for lr, color in zip(lrs, colors):
        model = FNNRegression(hidden_layers=[64, 32])
        t_loss, v_loss = train_model(
            model,
            train_loader,
            val_loader,
            learning_rate=lr,
            weight_decay=1e-2,
            epochs=80,
        )
        plt.plot(t_loss, label=f"LR={lr} Train", linestyle="--", color=color, alpha=0.6)
        plt.plot(v_loss, label=f"LR={lr} Val", linestyle="-", color=color, linewidth=2)

    finalize_plot("Exp 2: Impact of Learning Rate", "experiment_2_lr.png", save_dir)


def experiment_activation(train_loader, val_loader, save_dir):
    print("\n[Experiment 3] Activation Analysis...")
    acts = {
        "Sigmoid": nn.Sigmoid,
        "Tanh": nn.Tanh,
        "ReLU": nn.ReLU,
        "LeakyReLU": nn.LeakyReLU,
        "Swish": nn.SiLU,
    }
    plt.figure(figsize=(11, 6))
    colors = ["tab:blue", "tab:green", "tab:orange", "tab:red", "tab:purple"]

    for (name, act), color in zip(acts.items(), colors):
        model = FNNRegression(hidden_layers=[64, 32], activation_fn=act)
        t_loss, v_loss = train_model(
            model, train_loader, val_loader, weight_decay=1e-2, epochs=80
        )
        plt.plot(t_loss, label=f"{name} Train", linestyle="--", color=color, alpha=0.6)
        plt.plot(v_loss, label=f"{name} Val", linestyle="-", color=color, linewidth=2)

    finalize_plot(
        "Exp 3: Impact of Activation Functions", "experiment_3_activation.png", save_dir
    )


# ==========================================
# 5. MAIN FUNCTION
# ==========================================
if __name__ == "__main__":
    print("=" * 50)
    print("Diabetes dataset FNN Regression Experiment AutoRun Script")
    print("=" * 50)

    current_save_dir = get_save_path()

    train_loader, val_loader, _ = get_dataloaders(batch_size=16)
    print("\nData loading and partitioning complete")

    experiment_depth(train_loader, val_loader, current_save_dir)
    experiment_lr(train_loader, val_loader, current_save_dir)
    experiment_activation(train_loader, val_loader, current_save_dir)
    print("\nAll experiments are complete")
