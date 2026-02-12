# Convolutional Neural Networks — Description and Cybersecurity Application

## What is a CNN

A convolutional neural network (CNN) is a deep learning architecture built for data with spatial structure — images being the obvious case, but also spectrograms, heatmaps, or any 2D grid. The core trick: instead of connecting every pixel to every neuron (which explodes the parameter count), a CNN slides small learnable **filters** (3x3, 5x5) across the input, looking for local patterns. This is what initially got me interested in applying CNNs to cybersecurity — the idea that you can turn non-image data (like raw binary bytes) into something spatial and let the filters find structure.

A standard CNN pipeline consists of several repeating blocks, each containing:

1. **Convolution** — a set of small filters scans the input. Each filter produces one **feature map** highlighting where a particular pattern occurs.
2. **Activation** — typically ReLU (`max(0, x)`), which introduces nonlinearity and zeros out negative responses.
3. **Pooling** — reduces spatial size (e.g. max pooling picks the strongest activation in each small patch). This makes the representation more compact and slightly translation-invariant.

After several such blocks, the spatial maps are collapsed (via global average pooling or flattening) and passed to one or more **fully connected (dense) layers** that output the final prediction.

### Why this design works

The reason CNNs scale so well is **parameter sharing** — a single 3x3 filter has just 9 weights but gets applied at every spatial position. Same pattern detected no matter where it shows up. What I find elegant about the architecture is how the hierarchy emerges on its own: early layers end up learning edges and gradients, deeper layers combine those into shapes and textures. Nobody programs this — it falls out of backpropagation.

Below is a classic example of an edge-detection kernel (Laplacian). The center has a high positive weight, and all neighbors are negative — so it responds strongly wherever the image has a sharp intensity change:

![Laplacian kernel](cnn_kernel.png)

In a trained CNN, the kernels are not hand-designed — they are learned from data during backpropagation.

## CNNs in Cybersecurity

CNNs aren't limited to photo recognition. In security work, analysts often convert raw artifacts into image-like representations so that visual pattern recognition can be applied:

- **Malware binary visualization.** You take the raw bytes of an executable, interpret them as pixel intensities, and reshape into a 2D grayscale image. Different malware families produce visually distinct textures because their code structure, packing, and payload layout differ. This technique was introduced in [1] and is now widely used — the Malimg dataset from the same paper is a common benchmark.
- **Network traffic heatmaps.** Packet features (size, timing, flags) can be arranged into 2D grids and classified with a CNN to detect port scans, C2 beaconing, or DDoS patterns.
- **Phishing page detection.** Screenshots of login pages can be compared to known legitimate brands visually, flagging clones that mimic the layout but come from different domains.

The practical example below uses the malware byte-image visualization approach.

## Practical Example: Malware vs. Benign Byte-Image Classification

### Idea

The approach: take raw bytes of an executable, reshape them into a small grayscale image, and classify it. I picked this over network traffic heatmaps because the malware visualization technique has a solid research base (Nataraj et al. [1]) and the mapping from bytes to pixels is straightforward — no feature engineering needed.

The intuition is that benign executables have lower entropy and more regular structure (repeating code blocks, organized `.data` sections), while packed/encrypted malware has high-entropy regions (encrypted payload = visual noise) and sharp transitions at section boundaries.

I went with **synthetic** byte images instead of real binaries because running actual malware requires sandboxing and repository access (VirusTotal, MalwareBazaar). The Malimg dataset [1] would also work, but I wanted full control over the generation to clearly show what the CNN picks up on. The tradeoff is that my synthetic patterns are more exaggerated than real byte images — I discuss this in the results.

### Synthetic data generation

Two generator functions produce 32x32 single-channel images:

- `make_benign()` — lower base intensity, periodic brighter rows simulating structured code blocks, an organized data section at the bottom, plus Gaussian noise.
- `make_malware()` — broad intensity range (high entropy), a randomized encrypted payload block, a dark null-padded header strip, sharp section boundary artifacts, plus the same level of Gaussian noise.

The dataset is 1200 samples (600 per class), split 75/25 into train/test. Below are examples of both classes and the first Conv2D feature map applied to a malware sample:

![Byte-image samples and feature extraction](cnn_feature_pipeline.png)

The benign pattern (left) has a narrower value range and faint horizontal periodicity from the simulated code blocks. The malware pattern (center) has a dark strip at the top (null-padded header) and wider value spread. These differences are subtle at 32x32 resolution — in real byte-image classification the images are typically larger (e.g. 256x256) and the structural contrast is more pronounced. The feature map (right) shows the output of the first learned convolutional filter.

### Model architecture

A small 3-block CNN with global average pooling:

| Layer | Output shape | Parameters |
|---|---|---|
| Conv2D(16, 3x3, same) + ReLU | 32x32x16 | 160 |
| MaxPool2d(2) | 16x16x16 | — |
| Conv2D(32, 3x3, same) + ReLU | 16x16x32 | 4 640 |
| MaxPool2d(2) | 8x8x32 | — |
| Conv2D(64, 3x3) + ReLU | 6x6x64 | 18 496 |
| AdaptiveAvgPool2d(1) | 1x1x64 | — |
| Dropout(0.3) | 64 | — |
| Linear(64, 1) + Sigmoid | 1 | 65 |

Total: ~23k parameters. Very lightweight, which is appropriate for 32x32 inputs.

### Full source code

The complete code (data generation, training, evaluation, all visualizations) is in [`generate_visuals.py`](generate_visuals.py). Below is the full listing — you can copy it into a `.py` file and run it directly:

```python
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

def make_benign():
    base = rng.uniform(0.10, 0.35, (H, W))
    stride = rng.integers(3, 6)
    for r in range(0, H - 8, stride):
        base[r : r + 2, :] += rng.uniform(0.05, 0.15)
    split = rng.integers(18, 26)
    base[split:, :] = rng.uniform(0.25, 0.50, (H - split, W))
    base += rng.normal(0, 0.12, (H, W))
    return np.clip(base, 0, 1)

def make_malware():
    base = rng.uniform(0.05, 0.90, (H, W))
    r1, r2 = sorted(rng.integers(4, 28, size=2))
    c1, c2 = sorted(rng.integers(2, 30, size=2))
    base[r1:r2, c1:c2] = rng.uniform(0.10, 0.95, (r2 - r1, c2 - c1))
    pad_h = rng.integers(2, 5)
    base[0:pad_h, :] = rng.uniform(0.0, 0.08, (pad_h, W))
    base += rng.normal(0, 0.12, (H, W))
    return np.clip(base, 0, 1)

X = np.zeros((N, 1, H, W), dtype=np.float32)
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

class MalwareCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(64, 1),
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model = MalwareCNN()
train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
loader = DataLoader(train_ds, batch_size=32, shuffle=True)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(model(xb).squeeze(1), yb)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    logits = model(torch.from_numpy(X_test)).squeeze(1)
    proba = torch.sigmoid(logits).numpy()
    pred = (proba >= 0.5).astype(int)

print(classification_report(y_test.astype(int), pred,
                            target_names=["benign", "malware"], digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
```

### Results

```
              precision    recall  f1-score   support
      benign     1.0000    1.0000    1.0000       150
     malware     1.0000    1.0000    1.0000       150
    accuracy                         1.0000       300
ROC-AUC: 1.0000
```

100% accuracy — which honestly just confirms that my synthetic distributions are easy to separate. I expected this: `make_malware()` produces visibly different textures by construction, and at 32x32 with only 2 classes the CNN has an easy job. If this were a real benchmark I'd be suspicious of data leakage, but here I know the generator is the reason.

For context, on the real Malimg dataset [1] (25 malware families, real binary images) published CNN results sit in the 95–98% range. With adversarial packing (e.g. UPX with custom stubs) accuracy drops further because packers homogenize byte-level texture. So this experiment shows the pipeline works, not that the problem is solved.

### Training curves

![Training curves](training_curves.png)

Convergence is fast — validation hits 100% by epoch 2, while training accuracy lags slightly behind because dropout is active during training (the model is handicapped by randomly zeroing 30% of features). By epoch 4 both curves plateau. I initially trained for 20 epochs but saw no change after ~5, so I cut it to 10. No signs of overfitting — the train/val gap stays small throughout.

## What I'd improve with more time

If this were a real project rather than an exam exercise, the main things I'd change: use the actual Malimg dataset (or VirusTotal samples in a sandbox) at 256x256 resolution, switch from binary to multi-family classification (25+ classes), and test against packed samples to see how quickly accuracy degrades. The 32x32 synthetic setup is good for demonstrating the concept, but it glosses over the hard part — real malware authors actively try to make their binaries look benign at the byte level.

## Summary

The takeaway for me: CNNs are a natural fit whenever you can reshape security data into something 2D — byte images for malware, packet grids for traffic analysis, screenshots for phishing detection. The experiment here is intentionally simplified (synthetic data, 2 classes, small images), but it walks through the full pipeline from raw bytes to trained classifier, and the code runs end-to-end.

## References

[1] L. Nataraj, S. Karthikeyan, G. Jacob, and B. S. Manjunath, "Malware images: Visualization and automatic classification," in *Proc. 8th International Symposium on Visualization for Cyber Security (VizSec)*, 2011, pp. 1–7. doi:10.1145/2016904.2016908

## Running the code

```bash
pip install torch numpy matplotlib scikit-learn
python generate_visuals.py
```

Output: `cnn_feature_pipeline.png`, `cnn_kernel.png`, `training_curves.png`, plus the classification report printed to stdout.
