"""Visualize the Q, K, V projection: X @ W = Q/K/V."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

np.set_printoptions(precision=4, suppress=True)

# Same data as attn_numpy_demo.py
X = np.array([[[0.1, 0.2, 0.3, 0.4],
               [0.5, 0.4, 0.3, 0.2],
               [0.0, 0.1, 0.0, 0.1]]], dtype=np.float32)

Wq = np.array([[ 0.2, -0.1],
               [ 0.0,  0.1],
               [ 0.1,  0.2],
               [-0.1,  0.0]], dtype=np.float32)
Wk = np.array([[ 0.1,  0.1],
               [ 0.0, -0.1],
               [ 0.2,  0.0],
               [ 0.0,  0.2]], dtype=np.float32)
Wv = np.array([[ 0.1,  0.0],
               [-0.1,  0.1],
               [ 0.2, -0.1],
               [ 0.0,  0.2]], dtype=np.float32)

Q = X @ Wq
K = X @ Wk
V = X @ Wv

token_labels = ["tok 0", "tok 1", "tok 2"]

def heatmap(ax, data, title, row_labels, col_labels, cmap="RdBu_r"):
    im = ax.imshow(data, cmap=cmap, aspect="auto", vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels(row_labels, fontsize=9)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i,j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(data[i,j]) > 0.3 else "black")
    ax.set_title(title, fontsize=11, fontweight="bold")
    return im

fig = plt.figure(figsize=(18, 10))
gs = gridspec.GridSpec(3, 7, width_ratios=[3, 0.5, 2, 0.5, 2, 0.3, 1],
                       hspace=0.5, wspace=0.4)

names = ["Q", "K", "V"]
weights = [Wq, Wk, Wv]
results = [Q, K, V]
colors = ["#d62728", "#2ca02c", "#1f77b4"]

for row, (name, W, R, color) in enumerate(zip(names, weights, results, colors)):
    # X
    ax_x = fig.add_subplot(gs[row, 0])
    heatmap(ax_x, X[0], "X  (3×4)" if row == 0 else "",
            token_labels, [f"d{i}" for i in range(4)])
    if row > 0:
        ax_x.set_title("")

    # @ symbol
    ax_at = fig.add_subplot(gs[row, 1])
    ax_at.text(0.5, 0.5, "@", fontsize=22, ha="center", va="center", fontweight="bold")
    ax_at.axis("off")

    # W
    ax_w = fig.add_subplot(gs[row, 2])
    heatmap(ax_w, W, f"W{name.lower()}  (4×2)",
            [f"d{i}" for i in range(4)], [f"{name.lower()}{i}" for i in range(2)])

    # = symbol
    ax_eq = fig.add_subplot(gs[row, 3])
    ax_eq.text(0.5, 0.5, "=", fontsize=22, ha="center", va="center", fontweight="bold")
    ax_eq.axis("off")

    # Result
    ax_r = fig.add_subplot(gs[row, 4])
    heatmap(ax_r, R[0], f"{name}  (3×2)",
            token_labels, [f"{name.lower()}{i}" for i in range(2)])

    # Row label
    ax_label = fig.add_subplot(gs[row, 6])
    ax_label.text(0.5, 0.5, name, fontsize=28, ha="center", va="center",
                  fontweight="bold", color=color,
                  bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.15))
    ax_label.axis("off")

fig.suptitle("Q, K, V Projections:  each token's embedding (d_model=4) → query/key/value (d_k=2)",
             fontsize=13, fontweight="bold", y=0.97)

plt.savefig("/home/ubuntu/llm_from_scratch/part_1/qkv_projection.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved to part_1/qkv_projection.png")
