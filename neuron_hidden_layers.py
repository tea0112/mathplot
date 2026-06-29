import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("How Hidden Layers Solve Non-Linear Problems",
             fontsize=16, fontweight="bold", y=0.98)

# ── Generate concentric circle data (no sklearn) ──
n_per_class = 150
r_outer = 1.0
r_inner = 0.35
noise = 0.08

angle_outer = np.random.uniform(0, 2 * np.pi, n_per_class)
radius_outer = r_outer + np.random.normal(0, noise, n_per_class)
X_healthy = np.column_stack([radius_outer * np.cos(angle_outer),
                              radius_outer * np.sin(angle_outer)])

angle_inner = np.random.uniform(0, 2 * np.pi, n_per_class)
radius_inner = r_inner + np.random.normal(0, noise, n_per_class)
X_sick = np.column_stack([radius_inner * np.cos(angle_inner),
                           radius_inner * np.sin(angle_inner)])

X = np.vstack([X_healthy, X_sick])
y = np.array([0] * n_per_class + [1] * n_per_class)
healthy = y == 0
sick    = y == 1

# ── Panel 1: Original Non-Linear Data ──
ax1 = axes[0, 0]
ax1.scatter(X[healthy, 0], X[healthy, 1], c="#2ecc71", edgecolors="#27ae60",
            s=60, label="Healthy", zorder=3)
ax1.scatter(X[sick, 0], X[sick, 1], c="#e74c3c", edgecolors="#c0392b",
            s=60, label="Sick", zorder=3)

for angle in [0, np.pi / 4, np.pi / 2]:
    xs = np.cos(angle) * np.linspace(-1.5, 1.5, 100)
    ys = np.sin(angle) * np.linspace(-1.5, 1.5, 100)
    ax1.plot(xs, ys, "--", color="#95a5a6", alpha=0.5, linewidth=1)

ax1.set_title("Step 1: Original Problem", fontsize=13, fontweight="bold", pad=10)
ax1.set_xlabel("Sugar (x\u2081)", fontsize=11)
ax1.set_ylabel("Exercise (x\u2082)", fontsize=11)
ax1.legend(loc="upper right", fontsize=9, framealpha=0.9)
ax1.set_xlim(-1.6, 1.6); ax1.set_ylim(-1.6, 1.6)
ax1.set_aspect("equal"); ax1.grid(True, alpha=0.3)
ax1.annotate("No single straight line\ncan separate these!",
             xy=(0, 0), fontsize=10, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f9e79f",
                       ec="#f1c40f", alpha=0.9))

# ── Panel 2: Hidden Layer Neurons Make Cuts ──
ax2 = axes[0, 1]
ax2.scatter(X[healthy, 0], X[healthy, 1], c="#2ecc71", edgecolors="#27ae60",
            s=60, zorder=3)
ax2.scatter(X[sick, 0], X[sick, 1], c="#e74c3c", edgecolors="#c0392b",
            s=60, zorder=3)

cuts = [
    (-0.5, "v", "#3498db", "N1"),
    ( 0.5, "v", "#9b59b6", "N2"),
    (-0.5, "h", "#e67e22", "N3"),
    ( 0.5, "h", "#1abc9c", "N4"),
]
for pos, orient, color, label in cuts:
    if orient == "v":
        ax2.axvline(pos, color=color, lw=2.5, alpha=0.85,
                    label=f"{label}: x\u2081={pos}")
    else:
        ax2.axhline(pos, color=color, lw=2.5, alpha=0.85, linestyle="--",
                    label=f"{label}: x\u2082={pos}")

ax2.set_title("Step 2: Hidden Neurons Make Cuts", fontsize=13,
              fontweight="bold", pad=10)
ax2.set_xlabel("Sugar (x\u2081)", fontsize=11)
ax2.set_ylabel("Exercise (x\u2082)", fontsize=11)
ax2.legend(loc="upper right", fontsize=8, framealpha=0.9)
ax2.set_xlim(-1.6, 1.6); ax2.set_ylim(-1.6, 1.6)
ax2.set_aspect("equal"); ax2.grid(True, alpha=0.3)
ax2.annotate("Each neuron = one straight cut",
             xy=(0, -1.3), fontsize=10, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.4", fc="#d5f5e3",
                       ec="#27ae60", alpha=0.9))

# ── Panel 3: Warped Feature Space ──
ax3 = axes[1, 0]

def relu(z):
    return np.maximum(0, z)

# 4 hidden neurons: each makes a half-plane activation
H = np.column_stack([
    relu(-5 * X[:, 0] - 0.5),   # H1: left side
    relu( 5 * X[:, 0] - 0.5),   # H2: right side
    relu(-5 * X[:, 1] - 0.5),   # H3: bottom side
    relu( 5 * X[:, 1] - 0.5),   # H4: top side
])

ax3.scatter(H[healthy, 0], H[healthy, 1], c="#2ecc71", edgecolors="#27ae60",
            s=60, label="Healthy", zorder=3)
ax3.scatter(H[sick, 0], H[sick, 1], c="#e74c3c", edgecolors="#c0392b",
            s=60, label="Sick", zorder=3)

xb = np.linspace(-0.1, 3.0, 100)
ax3.plot(xb, 2.5 - xb, "k--", lw=2, alpha=0.7, label="Output neuron boundary")

ax3.set_title("Step 3: Warped Feature Space (H1 vs H2)", fontsize=13,
              fontweight="bold", pad=10)
ax3.set_xlabel("H1 = ReLU(-5\u00b7x\u2081 - 0.5)", fontsize=11)
ax3.set_ylabel("H2 = ReLU(5\u00b7x\u2081 - 0.5)", fontsize=11)
ax3.legend(loc="upper right", fontsize=9, framealpha=0.9)
ax3.set_xlim(-0.3, 3.0); ax3.set_ylim(-0.3, 3.0)
ax3.set_aspect("equal"); ax3.grid(True, alpha=0.3)
ax3.annotate("Data is now\nlinearly separable!",
             xy=(1.5, 1.5), fontsize=11, ha="center", va="center",
             fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f9e79f",
                       ec="#f1c40f", alpha=0.9))

# ── Panel 4: Final Separation in Original Space ──
ax4 = axes[1, 1]
theta = np.linspace(0, 2 * np.pi, 200)
ax4.plot(0.5 * np.cos(theta), 0.5 * np.sin(theta),
         color="#2c3e50", lw=3, label="Learned boundary", zorder=5)
ax4.scatter(X[healthy, 0], X[healthy, 1], c="#2ecc71", edgecolors="#27ae60",
            s=60, label="Healthy", zorder=3)
ax4.scatter(X[sick, 0], X[sick, 1], c="#e74c3c", edgecolors="#c0392b",
            s=60, label="Sick", zorder=3)

ax4.set_title("Step 4: Final Non-Linear Boundary", fontsize=13,
              fontweight="bold", pad=10)
ax4.set_xlabel("Sugar (x\u2081)", fontsize=11)
ax4.set_ylabel("Exercise (x\u2082)", fontsize=11)
ax4.legend(loc="upper right", fontsize=9, framealpha=0.9)
ax4.set_xlim(-1.6, 1.6); ax4.set_ylim(-1.6, 1.6)
ax4.set_aspect("equal"); ax4.grid(True, alpha=0.3)
ax4.annotate("Hidden layers + output neuron\n= non-linear decision boundary",
             xy=(0, -1.25), fontsize=10, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.4", fc="#d6eaf8",
                       ec="#2980b9", alpha=0.9))

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("/home/theo/workspace/mathplot/neuron_hidden_layers.png",
            dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close()
print("Saved: neuron_hidden_layers.png")
