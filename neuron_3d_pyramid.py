import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.random.seed(42)

# ── Generate concentric circle data ──
n = 200
angle_o = np.random.uniform(0, 2 * np.pi, n)
r_o = 1.0 + np.random.normal(0, 0.08, n)
X_h = np.column_stack([r_o * np.cos(angle_o), r_o * np.sin(angle_o)])

angle_i = np.random.uniform(0, 2 * np.pi, n)
r_i = 0.35 + np.random.normal(0, 0.08, n)
X_s = np.column_stack([r_i * np.cos(angle_i), r_i * np.sin(angle_i)])

X = np.vstack([X_h, X_s])
labels = np.array([0] * n + [1] * n)

# ── Hidden layer: 4 ReLU neurons (creates pyramid) ──
def relu(z):
    return np.maximum(0, z)

H1 = relu(-5 * X[:, 0] - 0.5)   # left fold
H2 = relu( 5 * X[:, 0] - 0.5)   # right fold
H3 = relu(-5 * X[:, 1] - 0.5)   # bottom fold
H4 = relu( 5 * X[:, 1] - 0.5)   # top fold

# Height = sum of all folds (pyramid peak at center)
Z = H1 + H2 + H3 + H4

# ── Build the 3D pyramid surface ──
res = 200
xg = np.linspace(-1.5, 1.5, res)
yg = np.linspace(-1.5, 1.5, res)
X1, X2 = np.meshgrid(xg, yg)

Z1 = relu(-5 * X1 - 0.5)
Z2 = relu( 5 * X1 - 0.5)
Z3 = relu(-5 * X2 - 0.5)
Z4 = relu( 5 * X2 - 0.5)
Zsurf = Z1 + Z2 + Z3 + Z4

# ── Plot ──
fig = plt.figure(figsize=(16, 7))

# --- Left: Flat input space ---
ax1 = fig.add_subplot(121)
healthy = labels == 0
sick = labels == 1
ax1.scatter(X[healthy, 0], X[healthy, 1], c="#2ecc71", edgecolors="#27ae60",
            s=50, label="Healthy", zorder=3)
ax1.scatter(X[sick, 0], X[sick, 1], c="#e74c3c", edgecolors="#c0392b",
            s=50, label="Sick", zorder=3)
ax1.set_title("Input Space (Flat 2D)", fontsize=14, fontweight="bold", pad=12)
ax1.set_xlabel("Sugar (x\u2081)", fontsize=12)
ax1.set_ylabel("Exercise (x\u2082)", fontsize=12)
ax1.legend(fontsize=10, loc="upper right")
ax1.set_xlim(-1.6, 1.6); ax1.set_ylim(-1.6, 1.6)
ax1.set_aspect("equal"); ax1.grid(True, alpha=0.3)
ax1.annotate("No straight line\nworks here",
             xy=(0, 0), fontsize=11, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.4", fc="#f9e79f",
                       ec="#f1c40f", alpha=0.9))

# --- Right: 3D warped space (pyramid) ---
ax2 = fig.add_subplot(122, projection="3d")
ax2.plot_surface(X1, X2, Zsurf, cmap="YlOrRd", alpha=0.6, edgecolor="none")
ax2.scatter(X[healthy, 0], X[healthy, 1], Z[healthy],
            c="#2ecc71", edgecolors="#27ae60", s=40, label="Healthy", zorder=5)
ax2.scatter(X[sick, 0], X[sick, 1], Z[sick],
            c="#e74c3c", edgecolors="#c0392b", s=40, label="Sick", zorder=5)

# Horizontal chop plane
xx = np.linspace(-1.5, 1.5, 10)
YY, XX = np.meshgrid(xx, xx)
ZZ = np.full_like(XX, 0.7)
ax2.plot_surface(XX, YY, ZZ, alpha=0.25, color="#3498db")

ax2.set_title("After Hidden Layer (3D Pyramid)", fontsize=14, fontweight="bold", pad=12)
ax2.set_xlabel("Sugar (x\u2081)", fontsize=11, labelpad=8)
ax2.set_ylabel("Exercise (x\u2082)", fontsize=11, labelpad=8)
ax2.set_zlabel("Activation Height", fontsize=11, labelpad=8)
ax2.view_init(elev=25, azim=-60)
ax2.legend(fontsize=9, loc="upper left")

fig.suptitle("The Origami Trick: Flat Paper → 3D Pyramid",
             fontsize=16, fontweight="bold", y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("/home/theo/workspace/mathplot/neuron_3d_pyramid.png",
            dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close()
print("Saved: neuron_3d_pyramid.png")
