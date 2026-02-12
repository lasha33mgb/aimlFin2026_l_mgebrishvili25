"""
Generate visualizations for the CNN cybersecurity report.
Trains a CNN on synthetic malware-vs-benign byte images and prints metrics.

Usage:  python generate_visuals.py
Output: cnn_feature_pipeline.png, cnn_kernel.png, training_curves.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

rng = np.random.default_rng(42)
torch.manual_seed(42)

N = 1200
H, W = 32, 32


# ---- synthetic data: malware-like vs benign-like byte images ----

def make_benign():
    """Structured byte pattern simulating a normal executable.

    Benign executables typically have lower entropy and more regular
    spatial structure: repeating code blocks, organized data sections.
    """
    base = rng.uniform(0.10, 0.35, (H, W))
    # code section: slightly brighter periodic rows (regularity signal)
    stride = rng.integers(3, 6)
    for r in range(0, H - 8, stride):
        base[r : r + 2, :] += rng.uniform(0.05, 0.15)
    # data section (bottom): moderate values
    split = rng.integers(18, 26)
    base[split:, :] = rng.uniform(0.25, 0.50, (H - split, W))
    # heavy noise to make the task non-trivial
    base += rng.normal(0, 0.12, (H, W))
    return np.clip(base, 0, 1)


def make_malware():
    """High-entropy pattern simulating a packed/encrypted executable.

    Packed malware has large near-random regions (encrypted payload)
    and abrupt value transitions at section boundaries.
    """
    base = rng.uniform(0.05, 0.90, (H, W))   # broad-range base
    # encrypted payload block (large high-entropy region)
    r1, r2 = sorted(rng.integers(4, 28, size=2))
    c1, c2 = sorted(rng.integers(2, 30, size=2))
    base[r1:r2, c1:c2] = rng.uniform(0.10, 0.95, (r2 - r1, c2 - c1))
    # null-byte header padding (small low-value strip)
    pad_h = rng.integers(2, 5)
    base[0:pad_h, :] = rng.uniform(0.0, 0.08, (pad_h, W))
    # heavy noise (same scale as benign)
    base += rng.normal(0, 0.12, (H, W))
    return np.clip(base, 0, 1)


print("Generating dataset ...")
X = np.zeros((N, 1, H, W), dtype=np.float32)  # channels-first for PyTorch
y = np.zeros(N, dtype=np.float32)

for i in range(N):
    if i % 2 == 0:
        X[i, 0] = make_benign()
    else:
        X[i, 0] = make_malware()
        y[i] = 1.0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


# ---- model ----

class MalwareCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


device = "cpu"
model = MalwareCNN().to(device)

train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# training loop with history
history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}

X_val_t = torch.from_numpy(X_test).to(device)
y_val_t = torch.from_numpy(y_test).to(device)

print("Training ...")
for epoch in range(10):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb).squeeze(1)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * xb.size(0)
        preds = (torch.sigmoid(out) >= 0.5).float()
        correct += (preds == yb).sum().item()
        total += xb.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    model.eval()
    with torch.no_grad():
        val_out = model(X_val_t).squeeze(1)
        val_loss = criterion(val_out, y_val_t).item()
        val_preds = (torch.sigmoid(val_out) >= 0.5).float()
        val_acc = (val_preds == y_val_t).sum().item() / len(y_val_t)

    history["loss"].append(epoch_loss)
    history["val_loss"].append(val_loss)
    history["accuracy"].append(epoch_acc)
    history["val_accuracy"].append(val_acc)
    print(f"  Epoch {epoch+1:2d}  loss={epoch_loss:.4f}  acc={epoch_acc:.4f}"
          f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

# final evaluation
model.eval()
with torch.no_grad():
    logits = model(X_val_t).squeeze(1)
    proba = torch.sigmoid(logits).cpu().numpy()
    pred = (proba >= 0.5).astype(int)

print("\n=== Classification Report ===")
print(classification_report(y_test.astype(int), pred,
                            target_names=["benign", "malware"], digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")


# ---- visualization 1: sample images + feature map ----

benign_idx = np.where(y_test == 0)[0][0]
malware_idx = np.where(y_test == 1)[0][0]

# extract first conv layer feature map
with torch.no_grad():
    sample = torch.from_numpy(X_test[malware_idx:malware_idx+1]).to(device)
    fmap = model.features[:2](sample)  # Conv2d + ReLU
    fmap = fmap.cpu().numpy()

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(X_test[benign_idx, 0], cmap="inferno")
axes[0].set_title("Benign byte pattern")
axes[0].axis("off")

axes[1].imshow(X_test[malware_idx, 0], cmap="inferno")
axes[1].set_title("Malware byte pattern")
axes[1].axis("off")

axes[2].imshow(fmap[0, 0], cmap="viridis")
axes[2].set_title("Conv2D feature map (filter 0)")
axes[2].axis("off")

fig.suptitle("Byte-image samples and first-layer feature extraction", fontsize=13)
fig.tight_layout()
fig.savefig("cnn_feature_pipeline.png", dpi=150)
plt.close(fig)
print("Saved cnn_feature_pipeline.png")


# ---- visualization 2: Laplacian kernel diagram ----

fig, ax = plt.subplots(figsize=(5, 5))
kernel = np.array([[-1, -1, -1],
                   [-1,  8, -1],
                   [-1, -1, -1]])
ax.imshow(kernel, cmap="RdBu_r", vmin=-2, vmax=9)
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(kernel[i, j]), ha="center", va="center",
                fontsize=20, fontweight="bold")
ax.set_title("3x3 Laplacian kernel", fontsize=14)
ax.set_xticks([])
ax.set_yticks([])
fig.tight_layout()
fig.savefig("cnn_kernel.png", dpi=150)
plt.close(fig)
print("Saved cnn_kernel.png")


# ---- visualization 3: training curves ----

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

epochs = range(1, len(history["accuracy"]) + 1)
ax1.plot(epochs, history["accuracy"], "o-", label="train")
ax1.plot(epochs, history["val_accuracy"], "o-", label="validation")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.set_title("Accuracy over epochs")
ax1.legend()

ax2.plot(epochs, history["loss"], "o-", label="train")
ax2.plot(epochs, history["val_loss"], "o-", label="validation")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.set_title("Loss over epochs")
ax2.legend()

fig.suptitle("Training curves", fontsize=13)
fig.tight_layout()
fig.savefig("training_curves.png", dpi=150)
plt.close(fig)
print("Saved training_curves.png")
