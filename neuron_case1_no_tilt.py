import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(8, 6))

sugar = np.linspace(0, 100, 200)
w2 = 0.5
b = -3
exercise_boundary = -b / w2  # = 6

ax.axhline(y=exercise_boundary, color='#2563eb', linewidth=2.5, label=f'Decision Boundary: Exercise = {exercise_boundary:.0f}')

ax.fill_between(sugar, exercise_boundary, 10, alpha=0.15, color='#22c55e')
ax.fill_between(sugar, 0, exercise_boundary, alpha=0.15, color='#ef4444')

ax.text(50, exercise_boundary + 1.2, 'Decision = YES (Healthy)', ha='center', fontsize=12, color='#16a34a', fontweight='bold')
ax.text(50, exercise_boundary - 1.5, 'Decision = NO (Not Healthy)', ha='center', fontsize=12, color='#dc2626', fontweight='bold')

examples = [
    (10, 7, 'A: 10g sugar, 7 exercise'),
    (80, 7, 'B: 80g sugar, 7 exercise'),
    (10, 4, 'C: 10g sugar, 4 exercise'),
    (80, 4, 'D: 80g sugar, 4 exercise'),
]
for sx, sy, label in examples:
    color = '#16a34a' if sy > exercise_boundary else '#dc2626'
    decision = 'YES' if sy > exercise_boundary else 'NO'
    ax.plot(sx, sy, 'o', markersize=10, color=color, zorder=5)
    ax.annotate(f'{label}\n→ {decision}', (sx, sy), textcoords="offset points",
                xytext=(12, 8), fontsize=8, color=color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=color, lw=1))

ax.set_xlabel('Sugar (grams)', fontsize=13, fontweight='bold')
ax.set_ylabel('Exercise (hours)', fontsize=13, fontweight='bold')
ax.set_title('Case 1: No Tilt — Sugar Weight = 0\nDecision Boundary is a Flat Horizontal Line', fontsize=14, fontweight='bold')
ax.set_xlim(0, 100)
ax.set_ylim(0, 10)
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='black', linewidth=0.5)
ax.axvline(x=0, color='black', linewidth=0.5)

plt.tight_layout()
plt.savefig('/home/theo/workspace/mathplot/neuron_case1_no_tilt.png', dpi=150, bbox_inches='tight')
print("Saved to ~/workspace/mathplot/neuron_case1_no_tilt.png")
plt.show()