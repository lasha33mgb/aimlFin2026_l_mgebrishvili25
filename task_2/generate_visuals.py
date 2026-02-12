"""
Generate attention heatmap and positional encoding visualizations
for the transformer cybersecurity report.

Usage:  python generate_visuals.py
Output: attention_heatmap.png, positional_encoding.png
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

rng = np.random.default_rng(42)

# ---- security-themed token sequence ----
# Scenario: two failed logins (401) from the same IP, then a successful one (200).
# This is a typical brute-force signature in web server logs.

tokens = [
    "POST", "/usr/login", "401",
    "ip=137.95.209.244",
    "POST", "/usr/login", "401",
    "POST", "/usr/login", "200",
]

d_model = 16
n_tokens = len(tokens)

# ---- token embeddings (random for demo) + sinusoidal positional encoding ----

X = rng.normal(size=(n_tokens, d_model))

pos = np.arange(n_tokens)[:, None]
i = np.arange(d_model)[None, :]
angles = pos / np.power(10000, (2 * (i // 2)) / d_model)

PE = np.zeros_like(angles)
PE[:, 0::2] = np.sin(angles[:, 0::2])
PE[:, 1::2] = np.cos(angles[:, 1::2])

H = X + PE  # final input to self-attention

# ---- self-attention ----

Q, K, V = H, H, H
scores = (Q @ K.T) / np.sqrt(d_model)
# stable softmax
weights = np.exp(scores - scores.max(axis=1, keepdims=True))
weights = weights / weights.sum(axis=1, keepdims=True)
context = weights @ V

print("Tokens:", tokens)
print(f"Attention matrix shape: {weights.shape}")
print(f"Context shape: {context.shape}")

# ---- plot 1: attention heatmap ----

short_labels = [t if len(t) <= 12 else t[:10] + "..." for t in tokens]

fig, ax = plt.subplots(figsize=(9, 8))
sns.heatmap(
    weights,
    xticklabels=short_labels,
    yticklabels=short_labels,
    annot=True, fmt=".2f",
    cmap="magma",
    cbar_kws={"label": "Attention weight"},
    ax=ax,
)
ax.set_xlabel("Key token")
ax.set_ylabel("Query token")
ax.set_title("Self-attention on security log tokens (query x key)")
fig.tight_layout()
fig.savefig("attention_heatmap.png", dpi=150)
plt.close(fig)
print("Saved attention_heatmap.png")

# ---- plot 2: positional encoding matrix ----

fig, ax = plt.subplots(figsize=(10, 5))
im = ax.imshow(PE, cmap="YlGnBu", aspect="auto")
ax.set_xlabel("Embedding dimension")
ax.set_ylabel("Token position")
ax.set_title("Positional encoding matrix")
fig.colorbar(im, ax=ax, label="Encoding value")
fig.tight_layout()
fig.savefig("positional_encoding.png", dpi=150)
plt.close(fig)
print("Saved positional_encoding.png")
