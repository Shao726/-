import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import math
import os
import warnings

# ==========================================
# 0. 基础配置
# ==========================================
warnings.filterwarnings('ignore')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass

torch.manual_seed(42)
np.random.seed(42)


# ==========================================
# 1. 模型定义
# ==========================================
class WeightedMSELoss(nn.Module):
    def __init__(self, non_zero_weight=2.0):
        super().__init__()
        self.non_zero_weight = non_zero_weight

    def forward(self, pred_noise, true_noise, batch_x_origin, target_idx):
        loss = (pred_noise - true_noise) ** 2
        # batch_x_origin 是归一化后的数据 (-1 到 1)
        # 对应 log 空间，-1 附近是无雨。假设 > -0.9 是有雨
        mask = (batch_x_origin[:, :, target_idx] > -0.9).float().unsqueeze(-1)
        weighted_loss = loss * (1 + (self.non_zero_weight - 1) * mask)
        return torch.mean(weighted_loss)


class DiffusionManager:
    def __init__(self, denoiser, timesteps=50):
        self.denoiser = denoiser.to(device)
        self.timesteps = timesteps
        self.betas = self._cosine_beta_schedule(timesteps).to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def _cosine_beta_schedule(self, timesteps, s=0.008):
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 0, 0.999)

    def add_noise(self, x, t):
        noise = torch.randn_like(x)
        sqrt_alpha = torch.sqrt(self.alphas_cumprod[t]).view(-1, 1, 1)
        sqrt_one_minus = torch.sqrt(1.0 - self.alphas_cumprod[t]).view(-1, 1, 1)
        return sqrt_alpha * x + sqrt_one_minus * noise, noise

    @torch.no_grad()
    def reconstruct(self, x_seq):
        self.denoiser.eval()
        x_current = torch.randn_like(x_seq).to(device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((x_seq.size(0),), i, device=device, dtype=torch.long)
            predicted_noise = self.denoiser(x_current, t)

            alpha = self.alphas[i]
            alpha_cum = self.alphas_cumprod[i]
            beta = self.betas[i]

            pred_mean = (1 / torch.sqrt(alpha)) * (
                    x_current - ((1 - alpha) / torch.sqrt(1 - alpha_cum)) * predicted_noise
            )
            z = torch.randn_like(x_current) if i > 0 else 0
            x_current = pred_mean + torch.sqrt(beta) * z

            # 在每一步生成后，强制让数值保持在 Scaler 的范围 [-1, 1] 内
            x_current = torch.clamp(x_current, -1.0, 1.0)

        return x_current


class LSTMDenoiser(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size + 1, hidden_size, num_layers,
                            batch_first=True, bidirectional=True, dropout=0.1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_size, input_size)
        )

    def forward(self, x, t):
        t_emb = t.view(-1, 1, 1).repeat(1, x.shape[1], 1).float() / 100.0
        x_input = torch.cat([x, t_emb], dim=-1)
        lstm_out, _ = self.lstm(x_input)
        return self.fc(lstm_out)


# ==========================================
# 2. 数据处理
# ==========================================

def clean_and_log_transform(df, feat_cols):
    df_clean = df.copy()
    limits = {
        'PRCP': (0, 1000), 'TEMP': (-60, 60),
        'MAX': (-60, 60), 'MIN': (-60, 60), 'DEWP': (-60, 60)
    }
    for col in feat_cols:
        if col in limits:
            min_v, max_v = limits[col]
            mask = (df_clean[col] < min_v) | (df_clean[col] > max_v)
            if mask.sum() > 0:
                df_clean.loc[mask, col] = np.nan
                df_clean[col] = df_clean[col].interpolate().fillna(0)

    if 'PRCP' in feat_cols:
        # log1p 变换
        df_clean['PRCP'] = np.log1p(df_clean['PRCP'])

    return df_clean


def inverse_transform_data(scaled_data, scaler, target_idx):
    # 1. 反归一化
    unscaled = scaler.inverse_transform(scaled_data)
    prcp_log = unscaled[:, target_idx]

    # 2. 物理上限截断
    prcp_log = np.clip(prcp_log, 0, 6.5)

    # 3. 指数还原
    prcp_phys = np.expm1(prcp_log)

    # 4. 清洗
    prcp_phys = np.nan_to_num(prcp_phys, nan=0.0, posinf=0.0, neginf=0.0)

    # 提高静噪门限
    threshold = 0.2
    prcp_phys[prcp_phys < threshold] = 0

    # 线性增益
    prcp_phys = prcp_phys * 1.5
    prcp_phys = np.maximum(prcp_phys, 0)

    return prcp_phys


def augment_data(vals, target_idx):
    prcp = vals[:, target_idx]
    indices = np.where(prcp > 0.1)[0]
    if len(indices) < 5: return vals

    # 保持 50% 的扩充数量，减小噪声幅度
    num = int(len(indices) * 0.5)
    aug_idx = np.random.choice(indices, num, replace=False)
    new_data = vals[aug_idx].copy()

    # 噪声从 0.1 降回 0.01
    noise = np.random.normal(0, 0.01, size=new_data.shape)
    new_data += noise

    return np.vstack([vals, new_data])


def create_sliding_window(data, seq_length=14):
    X = []
    for i in range(len(data) - seq_length + 1):
        X.append(data[i: i + seq_length])
    return np.array(X)


def visualize_results(loss_history, original, imputed, station_id, save_dir='.'):
    plt.figure(figsize=(15, 8))

    plt.subplot(2, 2, 1)
    plt.plot(loss_history)
    plt.title("Training Loss")
    plt.grid(alpha=0.3)

    plt.subplot(2, 2, 2)
    # 找有雨的区间
    w = 100
    if len(original) > w:
        start = max(0, pd.Series(original).rolling(w).sum().argmax() - w)
    else:
        start = 0
    end = min(start + w, len(original))

    plt.plot(original[start:end], 'k.', label='Original', alpha=0.5)
    plt.plot(imputed[start:end], 'r-', label='Imputed', alpha=0.8)
    plt.title(f"Detail ({start}-{end})")
    plt.legend()

    plt.subplot(2, 1, 2)
    valid_mask = np.isfinite(original) & np.isfinite(imputed)
    # 只看 0-150mm 的范围
    range_mask = (original < 150) & ((original > 0.1) | (imputed > 0.1))
    mask = valid_mask & range_mask

    y_true = original[mask]
    y_pred = imputed[mask]

    if len(y_true) > 0:
        sns.scatterplot(x=y_true, y=y_pred, alpha=0.6)
        m = max(10, y_true.max(), y_pred.max())
        plt.plot([0, m], [0, m], 'r--')

        try:
            r2 = r2_score(y_true, y_pred)
            plt.title(f"Consistency | R2: {r2:.3f}")
        except:
            plt.title("Consistency (Calc Error)")
    else:
        plt.title("No valid rain data for scatter plot")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/Analysis_{station_id}.png")
    plt.close()


# ==========================================
# 3. 主程序
# ==========================================
def run_experiment(input_path, output_path):
    print(f"Reading {input_path}...")
    if not os.path.exists(input_path):
        print("File not found")
        return
    df = pd.read_csv(input_path)

    feat_cols = ['PRCP', 'TEMP', 'MAX', 'MIN', 'DEWP']
    available = [c for c in feat_cols if c in df.columns]
    target_idx = available.index('PRCP')

    stations = df['STATION'].unique()
    all_res = []
    SEQ_LEN = 14

    for station in stations:
        print(f"\n>>> Station: {station}")
        s_df = df[df['STATION'] == station].sort_values('DATE').copy()

        # 1. 物理清洗 + Log 变换
        s_df_log = clean_and_log_transform(s_df, available)
        vals_log = s_df_log[available].values.astype(float)

        if len(vals_log) < SEQ_LEN + 20: continue

        # 2. MinMaxScaler (-1, 1)
        scaler = MinMaxScaler(feature_range=(-1, 1))
        scaler.fit(vals_log)

        aug_vals = augment_data(vals_log, target_idx)
        train_scaled = scaler.transform(aug_vals)
        original_scaled = scaler.transform(vals_log)

        # 3. Loader
        X_train = create_sliding_window(train_scaled, SEQ_LEN)
        loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
                            batch_size=64, shuffle=True)

        # 4. Model
        model = LSTMDenoiser(len(available)).to(device)
        diff = DiffusionManager(model, timesteps=50)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = WeightedMSELoss(non_zero_weight=6.0).to(device)

        # 5. Train
        model.train()
        loss_hist = []
        for epoch in range(60):  # 增加一点训练轮数
            epoch_loss = 0
            for batch in loader:
                x = batch[0].to(device)
                t = torch.randint(0, diff.timesteps, (x.size(0),), device=device)
                x_noisy, noise = diff.add_noise(x, t)
                pred = model(x_noisy, t)
                loss = criterion(pred, noise, x, target_idx)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
            loss_hist.append(epoch_loss / len(loader))

        # 6. Infer
        X_infer = create_sliding_window(original_scaled, SEQ_LEN)
        X_infer_t = torch.tensor(X_infer, dtype=torch.float32).to(device)

        model.eval()
        imputed_list = []
        with torch.no_grad():
            for i in range(0, len(X_infer_t), 256):
                batch = X_infer_t[i:i + 256]
                recon = diff.reconstruct(batch)
                imputed_list.append(recon[:, -1, :].cpu().numpy())

        imputed_scaled_arr = np.concatenate(imputed_list, axis=0)

        # 7. 反归一化
        final_prcp = inverse_transform_data(imputed_scaled_arr, scaler, target_idx)

        # 8. 原始数据还原
        valid_len = len(final_prcp)
        orig_prcp_log = vals_log[SEQ_LEN - 1: SEQ_LEN - 1 + valid_len, target_idx]
        orig_prcp = np.expm1(orig_prcp_log)

        visualize_results(loss_hist, orig_prcp, final_prcp, station)

        res = s_df.iloc[SEQ_LEN - 1:].head(valid_len).copy()
        res['PRCP_IMPUTED'] = final_prcp
        all_res.append(res)

    if all_res:
        pd.concat(all_res).to_csv(output_path, index=False)
        print("Done.")


if __name__ == "__main__":
    run_experiment("C:/Users/24257/Desktop/21data.csv", "21data_final_fix.csv")