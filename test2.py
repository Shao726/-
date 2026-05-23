import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import os
import warnings

# ==========================================
# 0. 基础配置
# ==========================================
warnings.filterwarnings('ignore')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running Task 2 on device: {device}")

try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass

torch.manual_seed(42)
np.random.seed(42)


# ==========================================
# 1. 数据预处理 (衔接任务一)
# ==========================================
def load_and_process_data(filepath, seq_len=12, pred_len=3):
    """
    将任务一的长表 (Long Format) 转换为时空张量 (B, T, N, F)
    """
    print(f">>> 1. Loading data from {filepath}...")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到文件: {filepath}，请先运行任务一生成数据！")

    df = pd.read_csv(filepath)

    # 优先使用补全后的数据
    target_col = 'PRCP_IMPUTED' if 'PRCP_IMPUTED' in df.columns else 'PRCP'
    print(f"    Target Column: {target_col}")

    # Pivot: 行=时间，列=站点
    # 确保时间排序
    df['DATE'] = pd.to_datetime(df['DATE'])
    df_pivot = df.pivot_table(index='DATE', columns='STATION', values=target_col)

    # 填充剩余的 NaN (防止 Pivot 产生空洞)
    df_pivot = df_pivot.fillna(0)

    # 获取站点列表
    stations = df_pivot.columns.tolist()
    data_matrix = df_pivot.values  # (Time, Nodes)

    # 归一化 (MinMax 0-1)
    # 暴雨预测对数值敏感，保留极大值特征，所以用 MinMax 比较好
    mean_val = data_matrix.mean()
    std_val = data_matrix.std()
    data_norm = (data_matrix - mean_val) / (std_val + 1e-5)

    # 构建滑窗 (X:过去 seq_len, Y:未来 pred_len)
    X, Y = [], []
    total_len = len(data_norm)
    for i in range(total_len - seq_len - pred_len):
        X.append(data_norm[i: i + seq_len])  # (Seq, Nodes)
        Y.append(data_norm[i + seq_len: i + seq_len + pred_len])  # (Pred, Nodes)

    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)  # (B, T, N, 1)
    Y = torch.tensor(np.array(Y), dtype=torch.float32).unsqueeze(-1)  # (B, T_out, N, 1)

    print(f"    Data Shape: X={X.shape}, Y={Y.shape}")
    print(f"    Num Stations: {len(stations)}")

    return X, Y, stations, mean_val, std_val


def get_adjacency_matrix(stations):
    """
    构建空间邻接矩阵
    """
    num_nodes = len(stations)

    coords = np.random.rand(num_nodes, 2) * 100

    # 计算欧氏距离
    dist = cdist(coords, coords, metric='euclidean')

    # 高斯核权重
    sigma = np.mean(dist)
    adj = np.exp(-dist ** 2 / (sigma ** 2))

    # 稀疏化 (只保留强相关)
    adj[adj < 0.1] = 0

    # 归一化 (D^-1 A)
    row_sum = np.sum(adj, axis=1)
    d_inv = np.power(row_sum, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.
    d_mat = np.diag(d_inv)
    norm_adj = d_mat.dot(adj)

    return torch.tensor(norm_adj, dtype=torch.float32).to(device)


# ==========================================
# 2. 模型定义: Phy-STGNN
# ==========================================

class GraphConv(nn.Module):
    """图卷积层 (Spatial GCN)"""

    def __init__(self, in_features, out_features):
        super(GraphConv, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        # x: (Batch, Time, Nodes, Features)
        # adj: (Nodes, Nodes)
        # AXW
        output = torch.einsum('nn, btnf -> btnf', adj, x)  # AX
        output = self.linear(output)  # W
        return torch.relu(output)


class TCNBlock(nn.Module):
    """时空卷积块 (Temporal Conv + Spatial GCN)"""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(TCNBlock, self).__init__()
        self.gcn = GraphConv(in_channels, out_channels)
        # 膨胀卷积提取长时序
        self.tcn = nn.Conv2d(out_channels, out_channels, (kernel_size, 1), padding=(1, 0), dilation=(1, 1))
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x, adj):
        # 1. 空间特征
        x_gcn = self.gcn(x, adj)

        # 2. 时间特征 (需要 permute 适配 Conv2d)
        # (B, T, N, F) -> (B, F, T, N)
        x_in = x_gcn.permute(0, 3, 1, 2)

        # Padding 处理以保持时间维度一致
        if x_in.shape[2] > 2:  # 简单处理
            x_tcn = self.tcn(x_in)
        else:
            x_tcn = x_in  # 序列太短就不卷了

        x_tcn = torch.relu(x_tcn)
        x_tcn = self.bn(x_tcn)

        # permute back
        out = x_tcn.permute(0, 2, 3, 1)

        # 残差连接
        if x.shape[-1] == out.shape[-1] and x.shape[1] == out.shape[1]:
            out = out + x
        return out


class PhySTGNN(nn.Module):
    def __init__(self, num_nodes, in_dim=1, hidden_dim=32, out_dim=1):
        super(PhySTGNN, self).__init__()

        # 编码器：两层时空块
        self.block1 = TCNBlock(in_dim, hidden_dim)
        self.block2 = TCNBlock(hidden_dim, hidden_dim)

        # 输出层：映射回降水数值
        self.output_layer = nn.Linear(hidden_dim, out_dim)

        # --- 物理参数 (可学习) ---
        # 扩散系数 D, 平流速度 v
        self.D = nn.Parameter(torch.tensor([0.1]))
        self.v = nn.Parameter(torch.tensor([0.1]))

    def forward(self, x, adj):
        # x: (B, T, N, 1)
        h = self.block1(x, adj)
        h = self.block2(h, adj)
        pred = self.output_layer(h)

        # 取最后一个时间步作为对未来的预测 (Many-to-One)
        # 或者取最后 pred_len 个 (Many-to-Many)
        # 这里为了配合 PINN Loss，我们返回整个序列用于计算差分
        return pred


# ==========================================
# 3. 物理约束 Loss (PINN)
# ==========================================
class PhysicsInformedLoss(nn.Module):
    def __init__(self, adj, alpha=0.1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.adj = adj
        self.alpha = alpha  # 物理项权重

    def forward(self, pred, target, input_seq, model_D, model_v):
        """
        pred: 模型预测的序列 (B, T_out, N, 1)
        target: 真实未来序列
        input_seq: 输入的历史序列 (用于计算时间导数的前一帧)
        """
        # 1. 数据误差
        # 假设 pred 输出的是未来的序列
        data_loss = self.mse(pred, target)

        # 2. 物理残差 (简化版平流扩散方程)
        # du/dt + v * du/dx = D * d2u/dx2

        # 时间导数 du/dt: (今 - 昨)
        # 使用 input_seq 的最后一帧作为 t-1
        u_t_minus_1 = input_seq[:, -1:, :, :]
        u_t = pred[:, 0:1, :, :]  # 预测的第一帧
        du_dt = u_t - u_t_minus_1

        # 空间导数 (利用图拉普拉斯近似)
        # du/dx ~ (Ax - x)
        u_curr = u_t.squeeze(-1).squeeze(1)  # (B, N)
        spatial_agg = torch.matmul(u_curr, self.adj)
        laplacian_u = spatial_agg - u_curr  # 近似拉普拉斯项

        # 物理残差
        # 确保维度匹配，这里做简单广播
        phy_residual = du_dt.squeeze() - (model_D * laplacian_u - model_v * laplacian_u)

        phy_loss = torch.mean(phy_residual ** 2)

        return data_loss + self.alpha * phy_loss, data_loss, phy_loss


# ==========================================
# 4. 训练与可视化
# ==========================================
def run_task2(input_csv):
    # 参数设置
    SEQ_LEN = 12  # 过去12小时
    PRED_LEN = 3  # 预测未来3小时
    BATCH_SIZE = 32
    EPOCHS = 50

    # 1. 加载数据
    X, Y, stations, mean_val, std_val = load_and_process_data(input_csv, SEQ_LEN, PRED_LEN)

    # 划分数据集
    train_size = int(len(X) * 0.8)
    train_data = TensorDataset(X[:train_size], Y[:train_size])
    test_data = TensorDataset(X[train_size:], Y[train_size:])

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    # 2. 初始化模型
    adj = get_adjacency_matrix(stations)
    model = PhySTGNN(num_nodes=len(stations)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    criterion = PhysicsInformedLoss(adj, alpha=0.5).to(device)

    # 3. 训练
    print(">>> 2. Training Phy-STGNN...")
    loss_hist = []

    for epoch in range(EPOCHS):
        model.train()
        ep_d_loss = 0
        ep_p_loss = 0

        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)

            optimizer.zero_grad()
            # 预测: 这里为了简化，我们让模型输出 pred_len 长度
            # 实际上 PhySTGNN forward 返回的是 hidden 映射，我们需要调整一下 forward
            # 简单起见，我们取 forward 结果的最后几帧，或者这就只预测 1 帧循环
            # 这里演示: 模型输出序列长度 = 输入长度，我们截取最后 PRED_LEN 个作为预测
            full_pred = model(bx, adj)

            # 假设模型输出维度和输入一样长，我们取最后 PRED_LEN 个与 Y 比较
            # 注意：这里需要根据 TCN 结构调整，这里做一个简单的切片演示
            pred_out = full_pred[:, -PRED_LEN:, :, :]

            # 计算 Loss
            loss, d_loss, p_loss = criterion(pred_out, by, bx, model.D, model.v)

            loss.backward()
            optimizer.step()

            ep_d_loss += d_loss.item()
            ep_p_loss += p_loss.item()

        avg_loss = (ep_d_loss + ep_p_loss) / len(train_loader)
        loss_hist.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: Data Loss={ep_d_loss:.4f}, Phy Loss={ep_p_loss:.4f}")
            print(f"   [Physics Params] D={model.D.item():.4f}, v={model.v.item():.4f}")

    # 4. 可视化
    print(">>> 3. Visualizing...")
    model.eval()
    preds = []
    trues = []

    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            full_p = model(bx, adj)
            p = full_p[:, -PRED_LEN:, :, :]
            preds.append(p.cpu().numpy())
            trues.append(by.numpy())

    # 拼接
    preds = np.concatenate(preds, axis=0)  # (N_sample, Pred_len, Nodes, 1)
    trues = np.concatenate(trues, axis=0)

    # 取第1个站点的第1个预测步长进行对比
    p_site = preds[:, 0, 0, 0]
    t_site = trues[:, 0, 0, 0]

    # 反归一化
    p_site = p_site * std_val + mean_val
    t_site = t_site * std_val + mean_val

    plt.figure(figsize=(12, 6))
    plt.plot(t_site[:200], label='Ground Truth', color='gray', alpha=0.6)
    plt.plot(p_site[:200], label='Phy-STGNN Prediction', color='red', linewidth=1.5)
    plt.title(f"Precipitation Prediction (Station: {stations[0]})")
    plt.legend()
    plt.savefig("Task2_Result.png")
    plt.show()
    print("Done.")


if __name__ == "__main__":
    # 输入任务一生成的文件名
    run_task2("21data_final_fix.csv")  # 或者是你最新的文件名