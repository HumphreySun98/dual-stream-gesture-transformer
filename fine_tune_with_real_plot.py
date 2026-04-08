import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 配置要和 main_gesture_experiments / fine_tune_with_real 保持一致
CLASSES = ["Open", "Close", "Cut", "Paste", "Maximize", "Minimize"]
SEQ_LEN = 80
INPUT_DIM = 126
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("figures", exist_ok=True)
print("Running fine-tuning (with plotting) on device:", DEVICE)


# ===== 1. 定义 DualStream 模型（和之前完全一致） =====
class DualStreamTransformer(nn.Module):
    def __init__(self, num_classes, d_model=128, nhead=4, num_layers=2,
                 use_velocity=True, use_pos_encoding=True):
        super().__init__()
        self.use_velocity = use_velocity
        self.use_pos_encoding = use_pos_encoding

        # spatial stream: pos(63)
        self.fc_s = nn.Linear(63, d_model)
        self.pos_s = nn.Parameter(torch.randn(1, SEQ_LEN, d_model))

        encoder_layer_s = nn.TransformerEncoderLayer(
            d_model, nhead, batch_first=True, dropout=0.1
        )
        self.enc_s = nn.TransformerEncoder(encoder_layer_s, num_layers)

        # temporal stream: vel(63)
        if use_velocity:
            self.fc_t = nn.Linear(63, d_model)
            self.pos_t = nn.Parameter(torch.randn(1, SEQ_LEN, d_model))
            encoder_layer_t = nn.TransformerEncoderLayer(
                d_model, nhead, batch_first=True, dropout=0.1
            )
            self.enc_t = nn.TransformerEncoder(encoder_layer_t, num_layers)

        fusion_dim = d_model * (2 if use_velocity else 1)
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: [B, T, 126]
        x_pos = x[:, :, :63]
        x_vel = x[:, :, 63:]

        emb_s = self.fc_s(x_pos)
        if self.use_pos_encoding:
            emb_s = emb_s + self.pos_s
        feat_s = self.enc_s(emb_s).mean(dim=1)

        feats = [feat_s]

        if self.use_velocity:
            emb_t = self.fc_t(x_vel)
            if self.use_pos_encoding:
                emb_t = emb_t + self.pos_t
            feat_t = self.enc_t(emb_t).mean(dim=1)
            feats.append(feat_t)

        combined = torch.cat(feats, dim=1)
        return self.fusion_head(combined)


# ===== 2. 加载 real_dataset.npz =====
data = np.load("real_dataset.npz")
X_real = data["X"]   # shape (N, 80, 126)
y_real = data["y"]   # shape (N,)
print("Loaded real_dataset.npz:", X_real.shape, y_real.shape)


class RealGestureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# Train/Val 划分（和之前一样）
X_train, X_val, y_train, y_val = train_test_split(
    X_real, y_real, test_size=0.3, random_state=42, stratify=y_real
)

train_loader = DataLoader(RealGestureDataset(X_train, y_train),
                          batch_size=4, shuffle=True)
val_loader = DataLoader(RealGestureDataset(X_val, y_val),
                        batch_size=4, shuffle=False)

print(f"Train size: {len(X_train)}, Val size: {len(X_val)}")


# ===== 3. 初始化模型 & 加载 synthetic 预训练权重 =====
model = DualStreamTransformer(len(CLASSES),
                              use_velocity=True,
                              use_pos_encoding=True).to(DEVICE)

ckpt_path = "checkpoints/DualStream_Full_best.pth"
print(f"Loading pretrained weights from {ckpt_path}")
state = torch.load(ckpt_path, map_store=DEVICE) if False else torch.load(ckpt_path, map_location=DEVICE)
model.load_state_dict(state)

# ===== 4. 设置优化器（小学习率） =====
optimizer = optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

EPOCHS = 20
best_val_acc = 0.0

# 用于画图的历史记录
train_acc_history = []
val_acc_history = []
loss_history = []

# ===== 5. 微调训练（同时记录曲线） =====
for epoch in range(1, EPOCHS + 1):
    model.train()
    correct = 0
    total = 0
    running_loss = 0.0

    for Xb, yb in train_loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out = model(Xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        pred = out.argmax(1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)

    train_acc = correct / total if total > 0 else 0.0

    # 验证
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for Xb, yb in val_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            out = model(Xb)
            pred = out.argmax(1)
            val_correct += (pred == yb).sum().item()
            val_total += yb.size(0)

    val_acc = val_correct / val_total if val_total > 0 else 0.0
    avg_loss = running_loss / max(len(train_loader), 1)

    train_acc_history.append(train_acc)
    val_acc_history.append(val_acc)
    loss_history.append(avg_loss)

    print(f"[Epoch {epoch:02d}/{EPOCHS}] "
          f"TrainAcc={train_acc:.3f}  ValAcc={val_acc:.3f}  "
          f"Loss={avg_loss:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(),
                   "checkpoints/DualStream_Full_finetuned.pth")
        print(f"  -> New best val acc, model saved.")

print("\nFine-tuning done. Best val acc =", best_val_acc)
print("Saved finetuned model to checkpoints/DualStream_Full_finetuned.pth")


# ===== 6. 画曲线并保存 =====

# (1) Accuracy 曲线
plt.figure(figsize=(6, 4))
plt.plot(range(1, EPOCHS + 1), train_acc_history, label="Train Acc")
plt.plot(range(1, EPOCHS + 1), val_acc_history, linestyle="--", label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Real Fine-Tuning Accuracy (Train vs Val)")
plt.legend()
plt.tight_layout()
acc_path = "figures/finetune_acc_curve.png"
plt.savefig(acc_path, dpi=300)
print(f"Saved accuracy curve to {acc_path}")

# (2) Loss 曲线
plt.figure(figsize=(6, 4))
plt.plot(range(1, EPOCHS + 1), loss_history, label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Real Fine-Tuning Training Loss")
plt.legend()
plt.tight_layout()
loss_path = "figures/finetune_loss_curve.png"
plt.savefig(loss_path, dpi=300)
print(f"Saved loss curve to {loss_path}")

