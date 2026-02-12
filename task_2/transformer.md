# Transformer Networks and Their Applications in Cybersecurity

## What makes the Transformer different

Before Transformers, sequence modeling meant RNNs or LSTMs — processing tokens one by one, left to right. The problem I kept running into when reading about LSTM-based security tools is the vanishing gradient issue: by the time the network reaches token 500 it has largely "forgotten" token 10. The Transformer [1] sidesteps this entirely with **self-attention** — every token directly looks at every other token in the same layer. No sequential bottleneck, and training parallelizes trivially on GPUs.

The main components:

1. **Token embedding** — maps each discrete input (word, event, log token) into a dense vector.
2. **Positional encoding** — since there's no recurrence, the model has no inherent sense of order. Sinusoidal functions are added to the embeddings so the model knows which position each token occupies (see visualization below).
3. **Multi-head self-attention** — the core mechanism. Each "head" learns a different type of relationship between tokens. With multiple heads, the model can simultaneously track different aspects of the sequence.
4. **Feed-forward block** — a small MLP applied independently to each token's representation after attention.
5. **Residual connections + LayerNorm** — standard deep learning tricks to make training stable when stacking many layers.

### Scaled dot-product attention

The attention computation for one head is:

\[
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
\]

Here Q (query), K (key), and V (value) are linear projections of the input. For each query token, the dot product with all keys measures relevance, softmax normalizes to a distribution, and the weighted sum of values produces the output. Division by \(\sqrt{d_k}\) keeps gradients stable.

So for each token in the sequence, the mechanism computes how relevant every other token is, and produces a weighted combination of their values.

## Why Transformers fit cybersecurity data

Security data is almost always sequential — access logs, auth events, shell histories, DNS queries, SIEM alerts. What makes it tricky for classical models is that attack patterns are often **non-adjacent**: an attacker probes credentials at 10:00, goes quiet for an hour, then escalates privileges at 11:00. An LSTM would struggle with that hour-long gap (the hidden state decays). A Transformer can directly attend from the escalation event back to the probe regardless of distance — which is exactly what you need for detecting multi-stage attacks.

This is why I chose a brute-force login scenario for the visualization below: it's a concrete case where the "success" event (200 OK) only makes sense in the context of earlier "failure" events (401), even if other tokens sit between them.

### Specific applications

The ones I found most convincing while researching this:

**Web log anomaly detection.** Tokenize requests as (method, path, status, IP prefix), train a Transformer to predict the next event, flag deviations. This is essentially next-token prediction applied to HTTP traffic — similar to how GPT predicts the next word, but over request sequences. Catches scanning patterns and exploit chains that look abnormal in context.

**Malicious command detection.** This one is practical for EDR tools — encode process launches, file ops, and registry changes as token sequences. A Transformer classifier can learn that `whoami → net user → mimikatz` is an attack chain, while the same commands in a different context (admin maintenance) are benign. The attention mechanism is what makes this context-sensitivity possible.

**Credential abuse detection.** Model per-user auth streams: location changes, device switches, failed/successful logins. Attention can correlate a suspicious geo-change with a later password reset even if normal events sit between them.

**SOC alert deduplication.** Use a Transformer encoder to embed alert descriptions, then cluster the embeddings. Reduces analyst fatigue by grouping semantically similar alerts — something regex-based rules handle poorly.

## Visualizations

### Attention mechanism

To show the attention computation pipeline, here is a 10-token sequence representing a brute-force login scenario from a web server log:

```
POST, /usr/login, 401, ip=137.95.209.244, POST, /usr/login, 401, POST, /usr/login, 200
```

Two failed login attempts (401) from the same IP, then a successful login (200). The heatmap below shows single-head self-attention weights computed on this sequence with random token embeddings + sinusoidal positional encoding (d_model=16):

![Attention heatmap](attention_heatmap.png)

Since the token embeddings are random (not learned), the specific weight values don't carry semantic meaning — this is about showing the **structure**, not interpreting individual weights. Each row is a query, each column is a key, rows sum to 1 after softmax. What's interesting is that even with random embeddings you can see positional effects: tokens tend to attend more strongly to nearby positions because the sinusoidal PE makes nearby positions more similar in the embedding space. In a trained model on real log data, you'd expect the `200` token to attend heavily to prior `401` tokens — that's the brute-force-then-success pattern a SOC analyst would look for.

### Positional encoding

The matrix below shows sinusoidal positional encoding values for 10 token positions across 16 embedding dimensions:

![Positional encoding](positional_encoding.png)

The pattern is visible: **low-index dimensions** (left side) oscillate fast — high-frequency signal for fine position discrimination. **High-index dimensions** (right side) barely change — low-frequency, coarse position info. Together they give each position a unique "fingerprint." I initially didn't understand why sinusoids specifically — the reason is that the dot product between any two position encodings depends only on their relative distance, which lets the model learn relative-position attention without seeing absolute positions directly.

## Python code

The complete code that generates both visualizations is in [`generate_visuals.py`](generate_visuals.py). Here is the core computation:

```python
import numpy as np

tokens = [
    "POST", "/usr/login", "401",
    "ip=137.95.209.244",
    "POST", "/usr/login", "401",
    "POST", "/usr/login", "200",
]

d_model = 16
n_tokens = len(tokens)

# random token embeddings (in practice these are learned)
rng = np.random.default_rng(42)
X = rng.normal(size=(n_tokens, d_model))

# sinusoidal positional encoding
pos = np.arange(n_tokens)[:, None]
i = np.arange(d_model)[None, :]
angles = pos / np.power(10000, (2 * (i // 2)) / d_model)
PE = np.zeros_like(angles)
PE[:, 0::2] = np.sin(angles[:, 0::2])
PE[:, 1::2] = np.cos(angles[:, 1::2])

H = X + PE  # embeddings + position info

# self-attention (single head)
Q, K, V = H, H, H
scores = (Q @ K.T) / np.sqrt(d_model)
weights = np.exp(scores - scores.max(axis=1, keepdims=True))
weights = weights / weights.sum(axis=1, keepdims=True)
context = weights @ V

print("Attention matrix shape:", weights.shape)   # (10, 10)
print("Context shape:", context.shape)             # (10, 16)
```

The `generate_visuals.py` script adds the matplotlib/seaborn code on top of this to produce the heatmap and the positional encoding plot.

## Summary

The main point I take away: Transformers solve the long-range dependency problem that makes RNNs/LSTMs struggle with multi-stage attacks (recon → access → lateral movement separated by hours). The attention mechanism handles this natively. The practical bottleneck isn't the architecture — it's tokenization. Security events (log lines, shell commands, alerts) need a vocabulary that captures the right features without making sequences too long. This is an active research area, and I think it's where most of the engineering effort goes in real deployments.

## References

[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, "Attention is all you need," in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017, pp. 5998–6008.

## Running the code

```bash
pip install numpy matplotlib seaborn
python generate_visuals.py
```

This produces `attention_heatmap.png` and `positional_encoding.png`.
