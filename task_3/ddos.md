# DDoS Attack Detection via Regression Analysis

## Goal

Identify the DDoS attack interval(s) in the provided web server log. The approach: aggregate requests per second, fit a linear regression baseline, and flag time periods where traffic significantly exceeds the predicted trend.

## Data

- **Source URL**: http://max.ge/aiml_final/l_mgebrishvili25_76543_server.log
- **Local copy**: [`l_mgebrishvili25_76543_server.log`](l_mgebrishvili25_76543_server.log) (in this folder)

The log file contains **67 375 HTTP requests** recorded on 2024-03-22, spanning roughly one hour (18:00 to 19:00, timezone +04:00). Each line follows a standard access-log format with a bracketed ISO timestamp.

## Analysis

### Step 1 — parsing and building the time series

Each log line has a bracketed ISO timestamp. I extract it with `\[(.*?)\]`, truncate to second precision, and count hits per second.

One thing I had to handle: some seconds have zero requests (pauses in traffic). My first version just skipped them, but that compressed the time axis and made the regression misleading — the gap between normal and attack traffic got undercounted because quiet seconds disappeared. The fix is a **uniform 1-second grid** from t_min to t_max, filling missing seconds with 0.

```python
TIMESTAMP_RE = re.compile(r"\[(.*?)\]")

def parse_requests_per_second(log_path: Path) -> Counter:
    counts: Counter = Counter()
    with log_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            m = TIMESTAMP_RE.search(line)
            if not m:
                continue
            dt = datetime.fromisoformat(m.group(1)).replace(microsecond=0)
            counts[dt] += 1
    return counts

def build_uniform_series(counts: Counter):
    t_min, t_max = min(counts), max(counts)
    times = []
    t = t_min
    while t <= t_max:
        times.append(t)
        t += timedelta(seconds=1)
    y = np.array([counts.get(t, 0) for t in times], dtype=float)
    return times, y
```

This gave me a series of **3 659 seconds** (about 61 minutes).

### Step 2 — linear regression baseline

I fit a simple linear regression over the whole series:

\[
\hat{y}_t = a \cdot t + b
\]

The slope came out to −0.00135, essentially flat. Normal traffic hovers around 18–20 req/s the whole hour, so the regression line is almost horizontal. Honestly, for this particular log a simple mean baseline would give nearly identical results — but if the log covered a longer period with a traffic ramp (morning rush, etc.), the linear trend would matter. I kept regression to make the approach generalizable.

Residuals:

\[
r_t = y_t - \hat{y}_t
\]

### Step 3 — threshold and interval detection

A second is flagged **anomalous** when its residual exceeds 3 standard deviations above the mean:

\[
r_t > \mu_r + 3\sigma_r
\]

This gave a threshold of **65.20** — so a second needs ~65+ more requests than the trend predicts to be flagged. I tried 2σ and 4σ as well: at 2σ too many borderline seconds get pulled in (the edges of the attack become fuzzy), at 4σ only the peak survives. 3σ gave the cleanest separation between the main attack body and normal traffic.

After flagging individual seconds, I grouped consecutive anomalous seconds into intervals and categorized them:

- **Sustained intervals** (≥ 10 seconds) — likely real DDoS
- **Short bursts** (< 10 seconds) — isolated spikes, possibly tail-end botnet activity or scanner probes

```python
slope, intercept = np.polyfit(x, y, 1)
trend = slope * x + intercept
residuals = y - trend
threshold = residuals.mean() + sigma * residuals.std(ddof=0)
anomaly_mask = residuals > threshold
```

Merging contiguous anomalies:

```python
if anom_idx.size:
    start = prev = anom_idx[0]
    for ix in anom_idx[1:]:
        if ix == prev + 1:
            prev = ix
        else:
            intervals.append((start, prev))
            start = prev = ix
    intervals.append((start, prev))
```

## Results

### Sustained DDoS interval

| Field | Value |
|---|---|
| Start | `2024-03-22 18:26:01+04:00` |
| End | `2024-03-22 18:27:59+04:00` |
| Duration | 119 seconds |
| Peak traffic | 154 req/s |
| Mean traffic | 117.85 req/s |

This is clearly the main attack. Traffic jumps from ~18 req/s to 100+ req/s and holds for almost exactly two minutes before dropping off. Peak of 154 req/s is about 8× the normal baseline. The sharp onset and abrupt end suggest a botnet that was switched on and off rather than a gradual ramp-up.

### Short anomalous bursts

After the main attack ends, there are 7 isolated single-second spikes between 18:29 and 18:31:

| Time | Peak (req/s) |
|---|---|
| 18:29:14 | 88 |
| 18:29:24 | 87 |
| 18:29:33 | 86 |
| 18:29:54 | 85 |
| 18:30:07 | 87 |
| 18:30:24 | 85 |
| 18:30:52 | 87 |

These are 4–5× normal but last only a single second each. I think these are tail-end botnet nodes that didn't get the shutdown signal immediately — the spacing (roughly 10–15 seconds apart) is too regular for random noise but too sparse for a sustained attack. Worth flagging for a SOC analyst even though they don't meet the sustained-attack threshold.

## Visualizations

### Traffic time series with regression line

Blue = raw requests/sec, orange = regression baseline, red dots = anomalous seconds (above 3σ), red shading = the sustained DDoS interval.

![Traffic regression](traffic_regression.png)

The attack is unmissable visually — the spike at 18:26–18:28 towers over everything else. What I also find informative is how quickly traffic normalizes: within about 30 seconds after the main attack ends the rate drops back to baseline. The scattered red dots at 18:29–18:30 are the single-second bursts from the table above.

### Residual distribution

The histogram shows how the residuals are distributed. Most seconds cluster around 0 (normal traffic fluctuation). The red dashed line is the 3-sigma threshold at 65.2. Everything to the right of it is flagged as anomalous.

![Residual histogram](residual_histogram.png)

The distribution is roughly normal with a right tail caused by the DDoS seconds. The 3-sigma cutoff sits cleanly between the normal cluster and the attack outliers.

## Limitations and what I'd do differently

- **Threshold tuning.** I settled on 3σ after trying 2σ and 4σ (see Step 3), but the "right" threshold really depends on the cost of false positives vs. missed detections. With labeled ground truth you'd do proper ROC analysis.
- **No IP breakdown.** I only looked at aggregate rate. A natural next step: during the attack window, count unique source IPs, check if they cluster in specific /24 subnets, and see whether the same IPs drive the post-attack bursts. This would help distinguish a distributed botnet flood from application-layer abuse by fewer IPs.
- **Attack type.** The pattern — sharp onset, 8× spike, 2-minute hold, abrupt cutoff — points to a volumetric flood. I also noticed varied HTTP methods and paths during the spike (GET, POST, DELETE on different endpoints), which is consistent with randomized botnet traffic rather than something like Slowloris.
- **Regression complexity.** Linear regression was enough here because traffic was flat. For a 24-hour log with daily patterns, I'd switch to polynomial regression or seasonal decomposition (e.g. STL).

## Source code

Full script: [`ddos_analysis.py`](ddos_analysis.py). It parses the log, runs regression, prints results, and generates both plots.

```bash
python ddos_analysis.py
```

Requirements: Python 3.10+, numpy, matplotlib.
