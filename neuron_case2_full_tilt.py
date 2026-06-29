import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(8, 6))

exercise = np.linspace(0, 10, 200)
w1 = 0.1
b = -5
sugar_boundary = -b / w1  # = 50

ax.axvline(x=sugar_boundary, color='#2563eb', linewidth=2.5, label=f'Decision Boundary: Sugar = {sugar_boundary:.0f}g')

ax.fill_betweenx(exercise, sugar_boundary, 100, alpha=0.15, color='#22c55e')
ax.fill_betweenx(exercise, 0, sugar_boundary, alpha=0.15, color='#ef4444')

ax.text(sugar_boundary + 8, 5, 'Decision = YES\n(Healthy)', ha='center', fontsize=12, color='#16a34a', fontweight='bold', rotation=90)
ax.text(sugar_boundary - 8, 5, 'Decision = NO\n(Not Healthy)', ha='center', fontsize=12, color='#dc2626', fontweight='bold', rotation=90)

examples = [
    (30, 2, 'A: 30g sugar, 2 exercise'),
    (30, 8, 'B: 30g sugar, 8 exercise'),
    (70, 2, 'C: 70g sugar, 2 exercise'),
    (70, 8, 'D: 70g sugar, 8 exercise'),
]
for sx, sy, label in examples:
    color = '#16a34a' if sx > sugar_boundary else '#dc2626'
    decision = 'YES' if sx > sugar_boundary else 'NO'
    ax.plot(sx, sy, 'o', markersize=10, color=color, zorder=5)
    offset_x = 12 if sx < sugar_boundary else -12
    ha = 'left' if sx < sugar_boundary else 'right'
    ax.annotate(f'{label}\n→ {decision}', (sx, sy), textcoords="offset points",
                xytext=(offset_x, 8), fontsize=8, color=color, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=color, lw=1), ha=ha)

ax.set_xlabel('Sugar (grams)', fontsize=13, fontweight='bold')
ax.set_ylabel('Exercise (hours)', fontsize=13, fontweight='bold')
ax.set_title('Case 2: Full Tilt — Exercise Weight = 0\nDecision Boundary is a Vertical Line', fontsize=14, fontweight='bold')
ax.set_xlim(0, 100)
ax.set_ylim(0, 10)
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3)
ax.axhline(y=0, color='black', linewidth=0.5)
ax.axvline(x=0, color='black', linewidth=0.5)

plt.tight_layout()
plt.savefig('/home/theo/workspace/mathplot/neuron_case2_full_tilt.png', dpi=150, bbox_inches='tight')
print("Saved to ~/workspace/mathplot/neuron_case2_full_tilt.png")
plt.show()