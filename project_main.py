import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
# import seaborn as sns  <-- Removed to avoid ModuleNotFoundError
import itertools # Added for confusion matrix plotting
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import os


CLASSES = ["Open", "Close", "Cut", "Paste", "Maximize", "Minimize"]
NUM_SAMPLES = 1200   
SEQ_LEN = 80         
INPUT_DIM = 126     
BATCH_SIZE = 32
EPOCHS = 30
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Running on device: {DEVICE}")

# ================= 1. Synthetic Data Generator=================

print("\n[Step 1] Generating Structured Synthetic Validation Data...")

X_data = []
Y_data = []

for i in range(NUM_SAMPLES):
    label = np.random.randint(0, len(CLASSES))
    

    data = np.random.normal(0, 0.2, (SEQ_LEN, INPUT_DIM)).astype(np.float32)
    
  
    t = np.linspace(0, np.pi * 4, SEQ_LEN)
    

    amplitude = 2.0 + label * 0.5
    wave = np.sin(t) * amplitude
    

    start_feat = label * 10
    end_feat = start_feat + 10
    data[:, start_feat:end_feat] += wave[:, np.newaxis]
    

    velocity = np.zeros_like(data)
    velocity[1:] = data[1:] - data[:-1]
    

    final_feat = np.concatenate([data[:, :63], velocity[:, :63]], axis=1)
    
    X_data.append(final_feat)
    Y_data.append(label)

print(f" Generated {len(X_data)} samples. Data Shape: {X_data[0].shape}")

# ================= 2Dual-Stream Architecture =================
class DualStreamTransformer(nn.Module):
    def __init__(self, num_classes, d_model=128, nhead=4, num_layers=2):
        super(DualStreamTransformer, self).__init__()
        
        # --- Stream A: Spatial Stream ---
        self.fc_s = nn.Linear(63, d_model)
        self.pos_s = nn.Parameter(torch.randn(1, SEQ_LEN, d_model))
        self.enc_s = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, batch_first=True, dropout=0.1),
            num_layers
        )
        
        # --- Stream B: Temporal Stream ---
        self.fc_t = nn.Linear(63, d_model)
        self.pos_t = nn.Parameter(torch.randn(1, SEQ_LEN, d_model))
        self.enc_t = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, batch_first=True, dropout=0.1),
            num_layers
        )
        
        # --- Late Fusion---
        self.fusion_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x):
        # Split Input: [Batch, Time, 126] -> [Spatial (63)] + [Temporal (63)]
        x_s = x[:, :, :63] 
        x_t = x[:, :, 63:] 
        
        # Stream A Forward
        emb_s = self.fc_s(x_s) + self.pos_s
        feat_s = self.enc_s(emb_s).mean(dim=1) # Global Average Pooling
        
        # Stream B Forward
        emb_t = self.fc_t(x_t) + self.pos_t
        feat_t = self.enc_t(emb_t).mean(dim=1)
        
        # Late Fusion
        combined = torch.cat([feat_s, feat_t], dim=1)
        return self.fusion_head(combined)

# ================= 3. Training Loop=================
print("\n[Step 2] Starting Training...")

class DS(Dataset):
    def __init__(self, x, y): 
        self.x = torch.tensor(np.array(x))
        self.y = torch.tensor(np.array(y), dtype=torch.long)
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]

X_train, X_test, y_train, y_test = train_test_split(X_data, Y_data, test_size=0.2, random_state=42)
train_loader = DataLoader(DS(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(DS(X_test, y_test), batch_size=BATCH_SIZE)

model = DualStreamTransformer(len(CLASSES)).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

history = {'train_acc': [], 'test_acc': [], 'loss': []}

for epoch in range(EPOCHS):
    model.train()
    correct = 0; total = 0; running_loss = 0
    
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
    
    # Validation
    model.eval()
    correct_t = 0; total_t = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            correct_t += (out.argmax(1) == y).sum().item()
            total_t += y.size(0)
    test_acc = correct_t / total_t
    
    history['train_acc'].append(train_acc)
    history['test_acc'].append(test_acc)
    history['loss'].append(running_loss / len(train_loader))
    
    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Loss: {history['loss'][-1]:.4f} | Train: {train_acc:.2%} | Test: {test_acc:.2%}")


print("\n[Step 3] Generating Figures for Report...")


plt.style.use('seaborn-v0_8-darkgrid') # 
plt.figure(figsize=(8, 5))
plt.plot(history['train_acc'], label='Training Accuracy', linewidth=2)
plt.plot(history['test_acc'], label='Validation Accuracy', linestyle='--', linewidth=2)
plt.title('Dual-Stream Transformer Learning Curve', fontsize=12)
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('training_curve.png', dpi=300)
print(" Saved: training_curve.png")


y_true = []
y_pred = []
model.eval()
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        y_true.extend(y.cpu().numpy())
        y_pred.extend(out.argmax(1).cpu().numpy())

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Confusion Matrix (Synthetic Validation)', fontsize=12)
plt.colorbar()
tick_marks = np.arange(len(CLASSES))
plt.xticks(tick_marks, CLASSES, rotation=45)
plt.yticks(tick_marks, CLASSES)


thresh = cm.max() / 2.
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(j, i, format(cm[i, j], 'd'),
             horizontalalignment="center",
             color="white" if cm[i, j] > thresh else "black")

plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300)
print(" Saved: confusion_matrix.png")

print("\nDONE! You are ready to write the report.")