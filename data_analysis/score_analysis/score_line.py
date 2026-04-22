import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CCCCCC",
    "axes.grid": True,
    "grid.color": "#E5E5E5",
    "grid.linewidth": 0.7,
})

# Data
data = {
    "Test 1":  [2, 4, 3, 4],
    "Test 2":  [2, 4, 3, 3.5],
    "Test 3":  [2, 4, 3, 4],
    "Test 4":  [2, 4, 3, 3.5],
    "Test 5":  [3, 2, 4, 1],
    "Test 6":  [2, 4, 3, 3.5],
    "Test 7":  [3, 4, 3, 2],
    "Test 8":  [3, 2, 4, 3],
    "Test 9":  [2, 3, 4, 4.5],
    "Test 10": [2, 4, 4, 4],
}

rounds = ["Round 1", "Round 2", "Round 3", "Round 4"]
x = np.arange(len(rounds))

all_scores = np.array(list(data.values()))
avgs = all_scores.mean(axis=0)
mins = all_scores.min(axis=0)
maxs = all_scores.max(axis=0)

fig, ax = plt.subplots(figsize=(8, 6))

# Light grey dataset range band
ax.fill_between(x, mins, maxs, alpha=0.15, color="#BBBBBB", linewidth=0, label="Score Range")

# Dashed min/max bounds
ax.plot(x, mins, color="#AAAAAA", linewidth=1, linestyle="--", alpha=0.7)
ax.plot(x, maxs, color="#AAAAAA", linewidth=1, linestyle="--", alpha=0.7)

# Main average line - dark, solid
ax.plot(x, avgs, color="#8B2323", linewidth=2.2, zorder=5, marker="o",
        markersize=9, markerfacecolor="#8B2323", markeredgecolor="white",
        markeredgewidth=1.8, label=f"Mean (overall={np.mean(avgs):.2f})")

# Score labels
for i, (xi, yi) in enumerate(zip(x, avgs)):
    ax.text(xi, yi + 0.16, f"{yi:.1f}", ha="center", va="bottom",
            fontsize=12, fontweight="bold", color="#333333", zorder=7)

# Delta annotations between rounds
for i in range(len(avgs) - 1):
    delta = avgs[i+1] - avgs[i]
    pct = (delta / avgs[i]) * 100
    mid_x = (x[i] + x[i+1]) / 2

    sign = "+" if pct >= 0 else ""
    color = "#2E7D32" if pct >= 0 else "#C62828"
    arrow = "\u2191" if pct >= 0 else "\u2193"

    label = f"R{i+1}\u2192R{i+2}: {sign}{pct:.0f}% ({arrow}{abs(delta):.2f})"
    ax.annotate(
        label, xy=(mid_x, 1.62), fontsize=9, fontweight="bold",
        color=color, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=color, linewidth=0.8, alpha=0.9),
    )

# Axes
ax.set_ylim(1.5, 4.5)
ax.set_yticks([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])
ax.set_xticks(x)
ax.set_xticklabels(rounds)
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
ax.tick_params(axis="both", direction="in", length=4, width=0.7, colors="#555555")

ax.set_title("Average Score Trend Across Rounds", pad=14)
ax.set_xlabel("Round")
ax.set_ylabel("Score")

# Legend - matching the reference style
ax.legend(loc="upper left", frameon=True, fancybox=False,
          edgecolor="#CCCCCC", framealpha=0.95, borderpad=0.6)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/round_trend.png", dpi=200, facecolor="white", bbox_inches="tight")
plt.savefig("/mnt/user-data/outputs/round_trend.pdf", facecolor="white", bbox_inches="tight")
print("Done")