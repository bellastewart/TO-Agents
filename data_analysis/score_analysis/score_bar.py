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
    "legend.fontsize": 9.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CCCCCC",
    "axes.grid": True,
    "grid.color": "#E5E5E5",
    "grid.linewidth": 0.7,
})

# Data
tests = [f"Test {i}" for i in range(1, 11)]
scores = {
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
n_tests = len(tests)
n_rounds = len(rounds)

# Group by round: each round cluster has n_tests bars
all_scores = np.array(list(scores.values()))  # (10, 4)
avgs = all_scores.mean(axis=0)

# Colors: muted academic palette
bar_colors = [
    "#6A994E",  # muted green
    "#4A7C9B",  # steel blue
    "#D4813F",  # warm terracotta
    "#8B5E83",  # dusty mauve
    "#C2553A",  # brick red
    "#5B8A72",  # sage
    "#B08D3B",  # dark gold
    "#7A6FA0",  # muted purple
    "#C47A7A",  # rose
    "#5C7E99",  # slate blue
]

fig, ax = plt.subplots(figsize=(11, 6))

bar_width = 0.07
group_positions = np.arange(n_rounds)

for t in range(n_tests):
    offset = (t - (n_tests - 1) / 2) * (bar_width + 0.008)
    vals = all_scores[t, :]
    ax.bar(group_positions + offset, vals, bar_width,
           color=bar_colors[t], edgecolor="white", linewidth=0.5,
           label=tests[t], zorder=3)

# Average markers
for r in range(n_rounds):
    ax.plot([group_positions[r] - 0.42, group_positions[r] + 0.42],
            [avgs[r], avgs[r]], color="#8B2323", linewidth=1.8,
            linestyle="--", zorder=4)
    ax.text(group_positions[r] + 0.44, avgs[r], f"$\\mu$={avgs[r]:.1f}",
            fontsize=9, color="#8B2323", fontweight="bold", va="center")

# Axes
ax.set_ylim(0, 5)
ax.set_yticks([0, 1, 2, 3, 4, 5])
ax.set_xticks(group_positions)
ax.set_xticklabels(rounds)
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f"))
ax.tick_params(axis="both", direction="in", length=4, width=0.7, colors="#555555")
ax.set_axisbelow(True)

ax.set_title("Scores by Round", pad=14)
ax.set_xlabel("Round")
ax.set_ylabel("Score")

# Legend
ax.legend(loc="upper left", frameon=True, fancybox=False,
          edgecolor="#CCCCCC", framealpha=0.95, borderpad=0.6,
          ncol=2, columnspacing=1.0, handlelength=1.2)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/round_bars.png", dpi=200, facecolor="white", bbox_inches="tight")
plt.savefig("/mnt/user-data/outputs/round_bars.pdf", facecolor="white", bbox_inches="tight")
print("Done")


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
    "legend.fontsize": 9.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CCCCCC",
    "axes.grid": True,
    "grid.color": "#E5E5E5",
    "grid.linewidth": 0.7,
})

# Data
tests = [f"Turn {i}" for i in range(1, 11)]
scores = {
    "Turn 1":  [2, 1, 3, 3, 4, 4, 4, 4, 4, 4],
    "Turn 2":  [2, 4, 3, 3, 3, 3, 3, 3, 3, 2],
    "Turn 3":  [2, 4, 3, 2, 2, 1, 3, 2, 4, 3],
    "Turn 4":  [3, 2, 3, 2, 2, 1, 2, 2, 1, 3],
    "Turn 5":  [2, 3, 3, 3, 4, 4, 4, 4, 4, 5],
    "Turn 6":  [2, 4, 3, 1, 4, 1, 1, 3, 4, 1],
    "Turn 7":  [2, 4, 4, 4, 4, 4, 3, 3, 3, 3],
    "Turn 8":  [2, 3, 4, 4, 4, 4, 3, 4, 3, 4],
    "Turn 9":  [2, 3, 4, 4, 4, 4, 4, 3, 2, 1],
    "Turn 10": [2, 4, 3, 4, 3, 3, 1, 1, 1, 1],
}
rounds = ["Orig"] + [f"Rev {i}" for i in range(2, 11)]

n_tests = len(tests)
n_rounds = len(rounds)

all_scores = np.array(list(scores.values()))  # (10, 10)
avgs = all_scores.mean(axis=0)

# Colors: muted academic palette
bar_colors = [
    "#6A994E",  # muted green
    "#4A7C9B",  # steel blue
    "#D4813F",  # warm terracotta
    "#8B5E83",  # dusty mauve
    "#C2553A",  # brick red
    "#5B8A72",  # sage
    "#B08D3B",  # dark gold
    "#7A6FA0",  # muted purple
    "#C47A7A",  # rose
    "#5C7E99",  # slate blue
]

fig, ax = plt.subplots(figsize=(16, 6))

bar_width = 0.07
group_positions = np.arange(n_rounds)

for t in range(n_tests):
    offset = (t - (n_tests - 1) / 2) * (bar_width + 0.008)
    vals = all_scores[t, :]
    ax.bar(group_positions + offset, vals, bar_width,
           color=bar_colors[t], edgecolor="white", linewidth=0.5,
           label=tests[t], zorder=3)

# Average markers
for r in range(n_rounds):
    ax.plot([group_positions[r] - 0.42, group_positions[r] + 0.42],
            [avgs[r], avgs[r]], color="#8B2323", linewidth=1.8,
            linestyle="--", zorder=4)
    ax.text(group_positions[r] + 0.44, avgs[r], f"$\\mu$={avgs[r]:.1f}",
            fontsize=8, color="#8B2323", fontweight="bold", va="center")

# Axes
ax.set_ylim(0, 5.5)
ax.set_yticks([0, 1, 2, 3, 4, 5])
ax.set_xticks(group_positions)
ax.set_xticklabels(rounds)
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0f"))
ax.tick_params(axis="both", direction="in", length=4, width=0.7, colors="#555555")
ax.set_axisbelow(True)
ax.set_title("Scores by Revision", pad=14)
ax.set_xlabel("Revision")
ax.set_ylabel("Score")

# Legend
ax.legend(loc="upper left", frameon=True, fancybox=False,
          edgecolor="#CCCCCC", framealpha=0.95, borderpad=0.6,
          ncol=2, columnspacing=1.0, handlelength=1.2)

plt.tight_layout()
plt.savefig("round_bars.png", dpi=200, facecolor="white", bbox_inches="tight")
plt.savefig("round_bars.pdf", facecolor="white", bbox_inches="tight")
print("Done")