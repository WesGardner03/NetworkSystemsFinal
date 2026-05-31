"""
Step 1: Single particle under dynamics (1) from Sepulchre et al.
  r_dot_k = e^(i*theta_k)       [position moves at unit speed in heading direction]
  theta_dot_k = u_k             [heading turns at rate u]

With constant u:
  u = 0  -> straight line
  u != 0 -> circle of radius 1/|u|

Use the slider to change u in real time.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider

# ── simulation parameters ──────────────────────────────────────────────
dt = 0.05        # time step
TRAIL = 300      # number of past positions to draw as a trail

# ── initial state ──────────────────────────────────────────────────────
r = np.complex128(0 + 0j)   # position in complex plane
theta = 0.0                  # heading angle (radians)
u = 0.3                      # constant steering control (initial)

trail_x = [r.real]
trail_y = [r.imag]

# ── figure setup ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 7))
plt.subplots_adjust(bottom=0.18)

ax.set_xlim(-15, 15)
ax.set_ylim(-15, 15)
ax.set_aspect('equal')
ax.set_facecolor('#0d0d1a')
fig.patch.set_facecolor('#0d0d1a')
ax.grid(True, color='#ffffff22', linewidth=0.5)
ax.set_title("Single Particle — eq. (1)", color='white', fontsize=13)
ax.tick_params(colors='white')
for spine in ax.spines.values():
    spine.set_edgecolor('#444')

trail_line, = ax.plot([], [], '-', color='#4fc3f7', linewidth=1, alpha=0.6)
dot, = ax.plot([], [], 'o', color='white', markersize=8, zorder=5)

# heading arrow showing e^(i*theta)
arrow_scale = 1.2
heading_arrow = ax.annotate('', xy=(0, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='#ff7043', lw=2))

info_text = ax.text(0.02, 0.97, '', transform=ax.transAxes,
    color='white', fontsize=10, va='top', fontfamily='monospace')

# ── slider ─────────────────────────────────────────────────────────────
ax_slider = plt.axes([0.15, 0.06, 0.7, 0.03], facecolor='#1a1a2e')
slider = Slider(ax_slider, 'u (steering)', -1.5, 1.5, valinit=u, color='#4fc3f7')
slider.label.set_color('white')
slider.valtext.set_color('white')

def on_slider(val):
    global u
    u = slider.val

slider.on_changed(on_slider)

# ── animation ──────────────────────────────────────────────────────────
def init():
    trail_line.set_data([], [])
    dot.set_data([], [])
    return trail_line, dot, heading_arrow, info_text

def update(frame):
    global r, theta, trail_x, trail_y

    # Euler integration of eq. (1)
    r = r + np.exp(1j * theta) * dt
    theta = theta + u * dt

    trail_x.append(r.real)
    trail_y.append(r.imag)
    if len(trail_x) > TRAIL:
        trail_x.pop(0)
        trail_y.pop(0)

    # auto-pan: keep particle centered if it drifts out
    margin = 3
    xc, yc = r.real, r.imag
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    if not (xlim[0] + margin < xc < xlim[1] - margin):
        hw = (xlim[1] - xlim[0]) / 2
        ax.set_xlim(xc - hw, xc + hw)
    if not (ylim[0] + margin < yc < ylim[1] - margin):
        hw = (ylim[1] - ylim[0]) / 2
        ax.set_ylim(yc - hw, yc + hw)

    trail_line.set_data(trail_x, trail_y)
    dot.set_data([r.real], [r.imag])

    # heading arrow
    ex = np.cos(theta) * arrow_scale
    ey = np.sin(theta) * arrow_scale
    heading_arrow.set_position((r.real, r.imag))
    heading_arrow.xy = (r.real + ex, r.imag + ey)
    heading_arrow.xytext = (r.real, r.imag)

    radius_str = f"ρ = {1/abs(u):.2f}" if abs(u) > 1e-4 else "ρ = ∞  (straight)"
    info_text.set_text(
        f"u = {u:+.3f}\n"
        f"θ = {theta % (2*np.pi):.2f} rad\n"
        f"{radius_str}"
    )

    return trail_line, dot, heading_arrow, info_text

ani = animation.FuncAnimation(
    fig, update, init_func=init,
    interval=int(dt * 1000), blit=False, cache_frame_data=False
)

plt.show()
