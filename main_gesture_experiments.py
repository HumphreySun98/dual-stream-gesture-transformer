import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import itertools
import random
import os

# =============== 0. Reproducibility ===============
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(0)

# =============== 1. Config ===============
CLASSES = ["Open", "Close", "Cut", "Paste", "Maximize", "Minimize"]
NUM_SAMPLES = 1200
SEQ_LEN = 80
INPUT_DIM = 126
BATCH_SIZE = 32
EPOCHS = 30
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("figures", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

print(f"Running on device: {DEVICE}")

# =============== 2. Synthetic Dataset Generator ===============
print("\n[Step 1] Generating Structured Synthetic Data...")

X_data = []
Y_data = []

for i in range(NUM_SAMPLES):
    label = np.random.randint(0, len(CLASSES))

    # base noise
    data = np.random.normal(0, 0.2, (SEQ_LEN, INPUT_DIM)).astype(np.float32)

    # temporal signal
    t = np.linspace(0, np.pi * 4, SEQ_LEN)
    amplitude = 2.0 + label * 0.5
    wave = np.sin(t) * amplitude

    # class-specific channel activation
    start_feat = label * 10
    end_feat = start_feat + 10
    data[:, start_feat:end_feat] += wave[:, np.newaxis]

    # velocity
    velocity = np.zeros_like(data)
    velocity[1:] = data[1:] - data[:-1]

    # final [pos(63) + vel(63)] = 126
    final_feat = np.concatenate([data[:, :63], velocity[:, :63]], axis=1)

    X_data.append(final_feat)
    Y_data.append(label)

X_data = np.array(X_data, dtype=np.float32)
Y_data = np.array(Y_data, dtype=np.int64)

print(f"Generated {len(X_data)} samples, each of shape {X_data[0].shape}")

# =============== 3. Dataset Wrapper ===============
class GestureDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


X_train, X_test, y_train, y_test = train_test_split(
    X_data, Y_data, test_size=0.2, random_state=42, stratify=Y_data
)
train_loader = DataLoader(GestureDataset(X_train, y_train),
                          batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(GestureDataset(X_test, y_test),
                         batch_size=BATCH_SIZE, shuffle=False)

# =============== 4. Models ===============
class DualStreamTransformer(nn.Module):
    """
    可配置：
      use_velocity: False 时只用位置流（相当于一个 ablation）
      use_pos_encoding: False 时去掉 learnable positional encoding
    """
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

        # fusion head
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
        x_pos = x[:, :, :63]          # [B, T, 63]
        x_vel = x[:, :, 63:]          # [B, T, 63]

        # Spatial stream
        emb_s = self.fc_s(x_pos)
        if self.use_pos_encoding:
            emb_s = emb_s + self.pos_s
        feat_s = self.enc_s(emb_s).mean(dim=1)  # [B, d]

        feats = [feat_s]

        # Temporal stream (optional)
        if self.use_velocity:
            emb_t = self.fc_t(x_vel)
            if self.use_pos_encoding:
                emb_t = emb_t + self.pos_t
            feat_t = self.enc_t(emb_t).mean(dim=1)
            feats.append(feat_t)

        combined = torch.cat(feats, dim=1)
        return self.fusion_head(combined)


class SingleStreamTransformer(nn.Module):
    """
    Baseline：只用位置流（pos），不使用 velocity。
    输入仍然是 [B, T, 126]，内部只取前 63 维。
    """
    def __init__(self, num_classes, d_model=128, nhead=4, num_layers=2,
                 use_pos_encoding=True):
        super().__init__()
        self.use_pos_encoding = use_pos_encoding

        self.fc = nn.Linear(63, d_model)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, batch_first=True, dropout=0.1
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        x_pos = x[:, :, :63]  # ignore velocity
        emb = self.fc(x_pos)
        if self.use_pos_encoding:
            emb = emb + self.pos
        feat = self.enc(emb).mean(dim=1)
        return self.head(feat)

# =============== 5. Training / Evaluation Helper ===============
def train_and_eval(model, model_name, epochs=EPOCHS):
    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    history = {"train_acc": [], "test_acc": [], "loss": []}
    best_test_acc = 0.0

    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0
        running_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pred = out.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        train_acc = correct / total
        history["train_acc"].append(train_acc)
        history["loss"].append(running_loss / len(train_loader))

        # evaluation
        model.eval()
        correct_t = 0
        total_t = 0
        all_true, all_pred = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                pred = out.argmax(1)
                correct_t += (pred == y).sum().item()
                total_t += y.size(0)
                all_true.extend(y.cpu().numpy())
                all_pred.extend(pred.cpu().numpy())
        test_acc = correct_t / total_t
        history["test_acc"].append(test_acc)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(),
                       f"checkpoints/{model_name}_best.pth")

        if (epoch + 1) % 5 == 0:
            print(f"[{model_name}] Epoch {epoch+1:02d}/{epochs} "
                  f"| Loss={history['loss'][-1]:.4f} "
                  f"| Train={train_acc:.3f} Test={test_acc:.3f}")

    # ----- plot learning curve -----
    plt.style.use("ggplot")
    plt.figure(figsize=(8, 4))
    plt.plot(history["train_acc"], label="Training", linewidth=2)
    plt.plot(history["test_acc"], "--", label="Validation", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} Learning Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/{model_name}_learning_curve.png", dpi=300)

    # ----- confusion matrix for best model -----
    model.load_state_dict(torch.load(f"checkpoints/{model_name}_best.pth",
                                     map_location=DEVICE))
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(out.argmax(1).cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix ({model_name})")
    plt.colorbar()
    tick_marks = np.arange(len(CLASSES))
    plt.xticks(tick_marks, CLASSES, rotation=45)
    plt.yticks(tick_marks, CLASSES)

    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], "d"),
                 ha="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(f"figures/{model_name}_confusion_matrix.png", dpi=300)

    print(f"[{model_name}] Best test acc = {best_test_acc:.4f}")
    return best_test_acc, history


# =============== 6. Run All Experiments ===============
if __name__ == "__main__":
    # 1) Dual-Stream (full model)
    dual_model = DualStreamTransformer(len(CLASSES),
                                       use_velocity=True,
                                       use_pos_encoding=True)
    train_and_eval(dual_model, "DualStream_Full")

    # 2) Baseline: Single-Stream (pos only)
    single_model = SingleStreamTransformer(len(CLASSES),
                                           use_pos_encoding=True)
    train_and_eval(single_model, "SingleStream_PosOnly")

    # 3) Ablation: Dual-Stream w/o velocity
    dual_no_vel = DualStreamTransformer(len(CLASSES),
                                        use_velocity=False,
                                        use_pos_encoding=True)
    train_and_eval(dual_no_vel, "DualStream_NoVelocity")

    # 4) Ablation: Dual-Stream w/o positional encodings
    dual_no_pos = DualStreamTransformer(len(CLASSES),
                                        use_velocity=True,
                                        use_pos_encoding=False)
    train_and_eval(dual_no_pos, "DualStream_NoPosEnc")




