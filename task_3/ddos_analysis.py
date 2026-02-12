"""
DDoS interval detection from web-server log via linear regression on
requests-per-second time series.

Usage:
    python ddos_analysis.py

Outputs:
    - console summary of detected intervals
    - traffic_regression.png   (time series + trend + anomalies)
    - residual_histogram.png   (residual distribution + threshold)
"""

import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np


LOG_FILENAME = "l_mgebrishvili25_76543_server.log"
TIMESTAMP_RE = re.compile(r"\[(.*?)\]")


# ---------- parsing ----------

def parse_requests_per_second(log_path: Path) -> Counter:
    """Read every log line, extract timestamp, count hits per second."""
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
    """
    Create a continuous 1-second time series from t_min to t_max,
    filling seconds that have zero requests with 0.
    This avoids compressing the time axis in the regression.
    """
    if not counts:
        return [], np.array([])
    t_min = min(counts)
    t_max = max(counts)
    times = []
    t = t_min
    while t <= t_max:
        times.append(t)
        t += timedelta(seconds=1)
    y = np.array([counts.get(t, 0) for t in times], dtype=float)
    return times, y


# ---------- detection ----------

def detect_intervals(times, y, sigma=3.0, min_sustained_sec=10):
    """
    1. Fit linear trend on the whole series.
    2. Compute residuals.
    3. Mark seconds where residual > mean + sigma * std as anomalous.
    4. Merge contiguous anomalous seconds into intervals.
    5. Separate sustained (>= min_sustained_sec) from short bursts.
    """
    n = len(y)
    x = np.arange(n, dtype=float)

    # linear regression
    slope, intercept = np.polyfit(x, y, 1)
    trend = slope * x + intercept
    residuals = y - trend

    mu = residuals.mean()
    sd = residuals.std(ddof=0)
    threshold = mu + sigma * sd

    anomaly_mask = residuals > threshold
    anom_idx = np.where(anomaly_mask)[0]

    # group contiguous indices
    intervals = []
    if anom_idx.size:
        start = prev = anom_idx[0]
        for ix in anom_idx[1:]:
            if ix == prev + 1:
                prev = ix
            else:
                intervals.append((start, prev))
                start = prev = ix
        intervals.append((start, prev))

    sustained, bursts = [], []
    for s, e in intervals:
        seg = y[s : e + 1]
        rec = dict(
            start=times[s],
            end=times[e],
            duration_sec=e - s + 1,
            peak_rps=int(seg.max()),
            mean_rps=round(float(seg.mean()), 2),
        )
        (sustained if rec["duration_sec"] >= min_sustained_sec else bursts).append(rec)

    return dict(
        slope=slope,
        intercept=intercept,
        trend=trend,
        residuals=residuals,
        threshold=threshold,
        anomaly_mask=anomaly_mask,
        sustained=sustained,
        bursts=bursts,
    )


# ---------- plotting ----------

def plot_traffic(times, y, info, path):
    # strip timezone so matplotlib plots local time as-is
    times_naive = [t.replace(tzinfo=None) for t in times]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(times_naive, y, lw=0.5, color="steelblue", label="Requests / sec")
    ax.plot(times_naive, info["trend"], lw=2, color="orange",
            label="Linear regression trend")

    mask = info["anomaly_mask"]
    t_a = [times_naive[i] for i in range(len(times_naive)) if mask[i]]
    y_a = y[mask]
    ax.scatter(t_a, y_a, s=12, color="red", zorder=5, label="Anomalous points")

    for iv in info["sustained"]:
        ax.axvspan(iv["start"].replace(tzinfo=None),
                   iv["end"].replace(tzinfo=None),
                   alpha=0.12, color="red", label="Sustained DDoS interval")

    ax.set_xlabel("Time")
    ax.set_ylabel("Requests/sec")
    ax.set_title("Web traffic with regression-based anomaly detection")

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


def plot_residuals(residuals, threshold, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(residuals, bins=60, color="steelblue", edgecolor="white", lw=0.3)
    ax.axvline(threshold, color="red", ls="--", lw=2,
               label=f"3-sigma threshold ({threshold:.1f})")
    ax.set_xlabel("Residual (observed - trend)")
    ax.set_ylabel("Frequency")
    ax.set_title("Residual distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path}")


# ---------- main ----------

def main():
    here = Path(__file__).resolve().parent
    log = here / LOG_FILENAME
    if not log.exists():
        raise FileNotFoundError(f"Log not found: {log}")

    print(f"Parsing {log.name} ...")
    counts = parse_requests_per_second(log)
    times, y = build_uniform_series(counts)
    print(f"  time range : {times[0]}  ->  {times[-1]}")
    print(f"  total seconds : {len(times)}")
    print(f"  total requests: {int(y.sum())}")
    print()

    info = detect_intervals(times, y, sigma=3.0, min_sustained_sec=10)

    print(f"Linear trend : y = {info['slope']:.5f}*t + {info['intercept']:.2f}")
    print(f"Residual threshold (mean + 3*std) : {info['threshold']:.2f}")
    print()

    print("=== Sustained DDoS intervals ===")
    if not info["sustained"]:
        print("  (none)")
    for iv in info["sustained"]:
        print(f"  {iv['start']}  ->  {iv['end']}")
        print(f"    duration : {iv['duration_sec']} s")
        print(f"    peak     : {iv['peak_rps']} req/s")
        print(f"    mean     : {iv['mean_rps']} req/s")
    print()

    print(f"=== Short anomalous bursts (< 10 s) ===")
    if not info["bursts"]:
        print("  (none)")
    for iv in info["bursts"]:
        print(f"  {iv['start']}  ->  {iv['end']}  "
              f"({iv['duration_sec']} s, peak {iv['peak_rps']} req/s)")
    print()

    print("Generating plots ...")
    plot_traffic(times, y, info, here / "traffic_regression.png")
    plot_residuals(info["residuals"], info["threshold"], here / "residual_histogram.png")
    print("Done.")


if __name__ == "__main__":
    main()
