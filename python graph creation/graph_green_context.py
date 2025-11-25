import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ------------------------------------------------------------------
# Data (built from your provided Timer Val end times and durations)
# ------------------------------------------------------------------
# Format: (display name, category, start_ms, end_ms, info_text)
events = [
    # Creation: small rounding can produce a tiny negative start; clamp to 0.0
    ("Create Green Context", "creation of green context", 0.0, 2.303424, "0.0023 ms"),
    ("H2D Data Transfer", "data transfer", 2.312897, 63.809250, "61.496 ms"),
    ("Kernel (8 SMs)", "kernel execution", 64.024902, 3191.374756, "8 SMs\n3127.35 ms"),
    ("Context Switch #1", "context switch", 3191.391972, 3191.396484, "0.00451 ms"),
    ("Kernel (16 SMs)", "kernel execution", 3191.401489, 4763.263672, "16 SMs\n1571.86 ms"),
    ("Context Switch #2", "context switch", 4763.272006, 4763.273926, "0.00192 ms"),
    ("Kernel (32 SMs)", "kernel execution", 4763.27887, 5550.387207, "32 SMs\n787.11 ms"),
    ("Context Switch #3", "context switch", 5550.398431, 5550.401855, "0.00342 ms"),
    ("Kernel (36 SMs)", "kernel execution", 5550.406921, 6251.135742, "36 SMs\n700.73 ms"),
]

color_map = {
    "creation of green context": "#27ae60",  # Nephritis Green
    "data transfer":             "#c0392b",  # Pomegranate Red
    "kernel execution":          "#2980b9",  # Belize Hole Blue
    "context switch":            "#f39c12",  # Orange
}

# ------------------------------------------------------------------
# Plot Setup
# ------------------------------------------------------------------
plt.rcParams['font.family'] = 'sans-serif'
fig, ax = plt.subplots(figsize=(16, 8), facecolor='#f8f9fa')
ax.set_facecolor('#f8f9fa')

# ------------------------------------------------------------------
# Rendering Loop
# ------------------------------------------------------------------
for i, (name, category, start, end, info_text) in enumerate(events):
    duration = end - start
    color = color_map[category]
    mid_point = (start + end) / 2

    # Draw bar or a visible marker for micro-events
    if duration < 1.0:
        ax.plot([start, start], [i - 0.3, i + 0.3], color=color, linewidth=4, solid_capstyle='round')
    else:
        ax.barh(i, duration, left=start, height=0.6, color=color, alpha=0.9, edgecolor=None)

    # Start time label (left)
    ax.text(start, i, f"{start:.1f}ms ", va='center', ha='right',
            fontsize=10, color='#555555', fontweight='light')

    # Info annotation: short events get arrow-style annotation, long events get text inside bar
    if duration < 100:
        # stagger arrow labels so they don't collide too much
        y_offset = 40 if i % 2 == 0 else 60
        ax.annotate(
            f"{info_text}",
            xy=(mid_point, i),
            xytext=(mid_point + 50, i - 0.45),
            textcoords='data',
            arrowprops=dict(arrowstyle="->", connectionstyle="angle,angleA=0,angleB=90,rad=10", color='#333'),
            fontsize=10, fontweight='bold', color='#333', ha='left', va='center',
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor='#cccccc', alpha=0.9)
        )
    else:
        ax.text(mid_point, i, info_text,
                ha='center', va='center', fontsize=11, fontweight='bold', color='white')

# ------------------------------------------------------------------
# Beautification
# ------------------------------------------------------------------
ax.set_yticks(range(len(events)))
ax.set_yticklabels([e[0] for e in events], fontsize=11, fontweight='medium', color='#333')
ax.invert_yaxis()

ax.set_xlabel("Timeline (milliseconds)", fontsize=12, fontweight='bold', labelpad=10, color='#333')
ax.tick_params(axis='x', colors='#555')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_color('#DDDDDD')

ax.grid(True, axis='x', linestyle='--', alpha=0.5, color='#cccccc')
ax.set_axisbelow(True)

plt.suptitle("GPU Execution Timeline: Dynamic SM Scaling",
             fontsize=18, fontweight='bold', color='#2c3e50', x=0.125, ha='left', y=0.96)
ax.set_title("Visualization of Green Context creation, Data Transfers, and Context Switching overheads",
             fontsize=12, color='#7f8c8d', loc='left', pad=15)

# Legend moved to the TOP RIGHT
legend_patches = [mpatches.Patch(color=v, label=k.replace("creation of green context", "Green Context Setup")
                                           .replace("data transfer", "H2D Transfer")
                                           .replace("kernel execution", "Kernel Compute")
                                           .replace("context switch", "Context Switch"))
                  for k, v in color_map.items()]

ax.legend(handles=legend_patches, loc='upper right', fontsize=10, frameon=True,
          facecolor='white', edgecolor='#eeeeee', framealpha=1, borderpad=1)

plt.tight_layout()

# ------------------------------------------------------------------
# SAVE THE FILE
# ------------------------------------------------------------------
plt.savefig("gpu_timeline_chart.png", dpi=300, bbox_inches='tight')

# Show plot
plt.show()
