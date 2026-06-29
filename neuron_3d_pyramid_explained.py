import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.gridspec as gridspec

np.random.seed(42)

# ── Data ──
n = 120
angle_o = np.random.uniform(0, 2 * np.pi, n)
X_h = np.column_stack([(1.0 + np.random.normal(0, 0.07, n)) * np.cos(angle_o),
                        (1.0 + np.random.normal(0, 0.07, n)) * np.sin(angle_o)])
angle_i = np.random.uniform(0, 2 * np.pi, n)
X_s = np.column_stack([(0.35 + np.random.normal(0, 0.07, n)) * np.cos(angle_i),
                        (0.35 + np.random.normal(0, 0.07, n)) * np.sin(angle_i)])
X = np.vstack([X_h, X_s])
labels = np.array([0] * n + [1] * n)
healthy = labels == 0
sick = labels == 1

def relu(z):
    return np.maximum(0, z)

# ── Surface grid ──
res = 150
xg = np.linspace(-1.5, 1.5, res)
yg = np.linspace(-1.5, 1.5, res)
X1, X2 = np.meshgrid(xg, yg)

# Four hidden neuron activations
folds = [
    ("Crease 1: Left fold",  -5 * X1 - 0.5, "#3498db"),
    ("Crease 2: Right fold",  5 * X1 - 0.5, "#9b59b6"),
    ("Crease 3: Bottom fold",-5 * X2 - 0.5, "#e67e22"),
    ("Crease 4: Top fold",    5 * X2 - 0.5, "#1abc9c"),
]

# ── Figure: 2 rows ──
# Row 1: 4 individual folds (2D heatmaps)
# Row 2: Left=combined pyramid 3D, Right=cross-section explanation
fig = plt.figure(figsize=(18, 14))
gs = gridspec.GridSpec(2, 4, hspace=0.35, wspace=0.35,
                       height_ratios=[1, 1.2])

fig.suptitle("The Origami Trick: How 4 Folds Create a Pyramid",
             fontsize=18, fontweight="bold", y=0.98)

# ── ROW 1: Individual neuron folds ──
for i, (title, Z_raw, color) in enumerate(folds):
    ax = fig.add_subplot(gs[0, i])
    Z_act = relu(Z_raw)
    im = ax.contourf(X1, X2, Z_act, levels=30, cmap="Greys", alpha=0.6)
    ax.contour(X1, X2, Z_act, levels=[0], colors="black", linewidths=2)
    ax.scatter(X[healthy, 0], X[healthy, 1], c="#2ecc71", edgecolors="#27ae60",
               s=25, zorder=5)
    ax.scatter(X[sick, 0], X[sick, 1], c="#e74c3c", edgecolors="#c0392b",
               s=25, zorder=5)
    ax.set_title(title, fontsize=12, fontweight="bold", color=color, pad=8)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x\u2081", fontsize=10)
    ax.set_ylabel("x\u2082", fontsize=10)
    side = "active (slope\u2191)" if i % 2 == 0 else "active (slope\u2191)"
    ax.annotate("Flat (0)", xy=(-1.2, 1.2), fontsize=9,
                bbox=dict(fc="white", ec="gray", alpha=0.8))
    ax.annotate("Sloped", xy=(0.5, 1.2), fontsize=9,
                bbox=dict(fc="#eee", ec="gray", alpha=0.8))

fig.text(0.5, 0.53, "Each neuron creates ONE crease: flat on one side, sloped on the other",
         ha="center", fontsize=13, fontstyle="italic", color="#555")

# ── ROW 2 LEFT: 3D combined pyramid ──
ax_3d = fig.add_subplot(gs[1, :2], projection="3d")
Z_sum = sum(relu(z) for _, z, _ in folds)
ax_3d.plot_surface(X1, X2, Z_sum, cmap="YlOrRd", alpha=0.7, edgecolor="none")
ax_3d.scatter(X[healthy, 0], X[healthy, 1], Z_sum[healthy.reshape(-1)] if False else
              relu(-5*X[healthy,0]-0.5) + relu(5*X[healthy,0]-0.5) +
              relu(-5*X[healthy,1]-0.5) + relu(5*X[healthy,1]-0.5),
              c="#2ecc71", edgecolors="#27ae60", s=30, label="Healthy")
ax_3d.scatter(X[sick, 0], X[sick, 1],
              relu(-5*X[sick,0]-0.5) + relu(5*X[sick,0]-0.5) +
              relu(-5*X[sick,1]-0.5) + relu(5*X[sick,1]-0.5),
              c="#e74c3c", edgecolors="#c0392b", s=30, label="Sick")
xx = np.linspace(-1.5, 1.5, 10)
YY, XX = np.meshgrid(xx, xx)
ZZ = np.full_like(XX, 1.0)
ax_3d.plot_surface(XX, YY, ZZ, alpha=0.3, color="#3498db")
ax_3d.set_title("Sum of All 4 Folds = 3D Pyramid", fontsize=14, fontweight="bold", pad=15)
ax_3d.set_xlabel("x\u2081", fontsize=11, labelpad=8)
ax_3d.set_ylabel("x\u2082", fontsize=11, labelpad=8)
ax_3d.set_zlabel("Height (sum of activations)", fontsize=11, labelpad=8)
ax_3d.view_init(elev=28, azim=-55)
ax_3d.legend(fontsize=9, loc="upper left")

# ── ROW 2 RIGHT: Cross-section explanation ──
ax_cs = fig.add_subplot(gs[1, 2:])
ax_cs.set_title("Cross-Section: Why the Peak = Sick", fontsize=14, fontweight="bold", pad=12)

# Show a 1D slice through the center (y=0)
x_slice = np.linspace(-1.5, 1.5, 300)
h1 = relu(-5 * x_slice - 0.5)
h2 = relu( 5 * x_slice - 0.5)
h3 = relu(-5 * 0 - 0.5)      # y=0 slice
h4 = relu( 5 * 0 - 0.5)      # y=0 slice
z_slice = h1 + h2 + h3 + h4

ax_cs.fill_between(x_slice, z_slice, alpha=0.3, color="#e74c3c")
ax_cs.plot(x_slice, z_slice, color="#c0392b", linewidth=3, label="Height profile (y=0 slice)")

# Mark sick zone
ax_cs.axvspan(-0.5, 0.5, alpha=0.25, color="#e74c3c", label="Sick zone (center)")
ax_cs.axvline(-0.5, color="#c0392b", linestyle="--", alpha=0.6)
ax_cs.axvline(0.5, color="#c0392b", linestyle="--", alpha=0.6)

# Chop line
ax_cs.axhline(1.0, color="#3498db", linewidth=2.5, linestyle="-",
              label="Output neuron chop (threshold)")

# Annotations
ax_cs.annotate("PEAK\n(Sick points land here)",
               xy=(0, 4.0), xytext=(0.8, 4.5),
               fontsize=12, fontweight="bold", color="#c0392b",
               arrowprops=dict(arrowstyle="->", color="#c0392b", lw=2),
               ha="center")
ax_cs.annotate("BASE\n(Healthy points land here)",
               xy=(1.2, 0), xytext=(1.2, 2.5),
               fontsize=11, color="#27ae60",
               arrowprops=dict(arrowstyle="->", color="#27ae60", lw=2),
               ha="center")
ax_cs.annotate("Chop!\nThreshold = 1.0",
               xy=(-1.0, 1.0), xytext=(-1.3, 3.0),
               fontsize=11, fontweight="bold", color="#3498db",
               arrowprops=dict(arrowstyle="->", color="#3498db", lw=2),
               ha="center")

ax_cs.set_xlabel("x\u2081 (Sugar) — slice through center", fontsize=12)
ax_cs.set_ylabel("Activation Height", fontsize=12)
ax_cs.set_xlim(-1.5, 1.5)
ax_cs.set_ylim(-0.3, 6)
ax_cs.legend(fontsize=10, loc="upper right")
ax_cs.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("/home/theo/workspace/mathplot/neuron_3d_pyramid_explained.png",
            dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close()
print("Saved: neuron_3d_pyramid_explained.png")
