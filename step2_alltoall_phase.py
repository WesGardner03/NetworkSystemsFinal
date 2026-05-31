"""
Step 2: N particles with all-to-all phase coupling (eq. 5, m=1)

  r_dot_k = e^(i*theta_k)
  theta_dot_k = u_k

  u_k = omega0 - K/N * sum_{j=1}^{N} sin(theta_k - theta_j)

K < 0  ->  synchronization  (parallel formation, all headings align)
K > 0  ->  balancing        (splay state, headings spread evenly)
K = 0  ->  no coupling      (free motion)
omega0 != 0  ->  circular formations of radius rho0 = 1/|omega0|

Saddle point IC:
  Critical points of U_1 satisfy  sin(theta_k - Psi) = 0  for all k,
  where Psi = arg(p_theta).  This means every theta_k is either Psi or
  Psi + pi.  The synchronized state and balanced state are the only stable
  attractors; all mixed splits are unstable saddle points.
  Example: n_plus particles at 0, n_minus at pi  ->  |p_theta| = |n+ - n-| / N
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import matplotlib.cm as cm

# ── parameters ─────────────────────────────────────────────────────────
N = 6           # number of particles
dt = 0.05       # time step
TRAIL = 200     # trail length

# ── control law ────────────────────────────────────────────────────────
def compute_controls(theta, K, omega0):
    """
    All-to-all gradient control (eq. 5, m=1) plus constant bias omega0:
      u_k = omega0 - K/N * sum_j sin(theta_k - theta_j)

    omega0 = 0  -> straight-line formations
    omega0 != 0 -> circular formations of radius rho0 = 1/|omega0|
    K < 0       -> synchronization (headings converge)
    K > 0       -> balancing       (headings spread to splay state)
    """
    N = len(theta)
    coupling = np.array([-(K / N) * np.sum(np.sin(theta[k] - theta)) for k in range(N)])
    return omega0 + coupling


# ── initial state ──────────────────────────────────────────────────────
def init_particles(N, spread=5.0):
    """Random positions in a small region, random headings."""
    r = (np.random.rand(N) - 0.5) * spread + 1j * (np.random.rand(N) - 0.5) * spread
    theta = np.random.uniform(0, 2 * np.pi, N)
    return r, theta

np.random.seed(42)
r, theta = init_particles(N)
K      = -0.5   # initial gain
omega0 = 0.0    # initial angular bias
perturb = False # whether to add tiny noise each step

colors = cm.tab10(np.linspace(0, 1, N))
trails = [[rk.real] for rk in r], [[rk.imag] for rk in r]  # (xs, ys)
trail_xs, trail_ys = trails

# ── figure ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(9, 8))
fig.patch.set_facecolor('#0d0d1a')
plt.subplots_adjust(bottom=0.22, right=0.72)

ax = fig.add_axes([0.08, 0.22, 0.60, 0.72])
ax.set_facecolor('#0d0d1a')
ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)
ax.set_aspect('equal')
ax.grid(True, color='#ffffff15', linewidth=0.5)
ax.set_title("All-to-all phase coupling — eq. (5)", color='white', fontsize=13)
ax.tick_params(colors='#aaa')
for spine in ax.spines.values():
    spine.set_edgecolor('#333')

# order parameter circle (unit circle in inset)
ax_op = fig.add_axes([0.74, 0.55, 0.22, 0.38])
ax_op.set_facecolor('#0d0d1a')
ax_op.set_xlim(-1.4, 1.4)
ax_op.set_ylim(-1.4, 1.4)
ax_op.set_aspect('equal')
ax_op.set_title("|pθ|", color='white', fontsize=10)
ax_op.tick_params(colors='#aaa', labelsize=7)
for spine in ax_op.spines.values():
    spine.set_edgecolor('#333')
circle = plt.Circle((0, 0), 1, fill=False, color='#444', linewidth=1)
ax_op.add_patch(circle)

# ── artists ────────────────────────────────────────────────────────────
trail_lines = [ax.plot([], [], '-', color=colors[k], linewidth=0.8, alpha=0.5)[0]
               for k in range(N)]
dots = [ax.plot([], [], 'o', color=colors[k], markersize=7, zorder=5)[0]
        for k in range(N)]
heading_arrows = []
for k in range(N):
    arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle='->', color=colors[k], lw=1.5))
    heading_arrows.append(arr)

# order parameter arrow & dots on unit circle
op_arrow = ax_op.annotate('', xy=(0, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='white', lw=2))
phase_dots = [ax_op.plot([], [], 'o', color=colors[k], markersize=5)[0]
              for k in range(N)]
op_text = ax_op.text(0, -1.3, '', color='white', fontsize=8,
                     ha='center', va='top', fontfamily='monospace')

info_text = fig.text(0.74, 0.50, '', color='white', fontsize=9,
                     va='top', fontfamily='monospace')

# ── sliders & buttons ──────────────────────────────────────────────────
ax_K   = plt.axes([0.10, 0.17, 0.58, 0.025], facecolor='#1a1a2e')
ax_W   = plt.axes([0.10, 0.13, 0.58, 0.025], facecolor='#1a1a2e')
ax_N   = plt.axes([0.10, 0.08, 0.58, 0.025], facecolor='#1a1a2e')
ax_btn        = plt.axes([0.10, 0.02, 0.13, 0.04], facecolor='#1a1a2e')
ax_btn_saddle = plt.axes([0.25, 0.02, 0.18, 0.04], facecolor='#1a1a2e')
ax_btn_perturb= plt.axes([0.45, 0.02, 0.22, 0.04], facecolor='#1a1a2e')

sl_K = Slider(ax_K, 'K (gain)',       -2.0, 2.0, valinit=K,      color='#4fc3f7')
sl_W = Slider(ax_W, 'ω₀ (bias)',     -1.5, 1.5, valinit=omega0, color='#ce93d8')
sl_N = Slider(ax_N, 'N (particles)',  2,   20,   valinit=N, valstep=1, color='#81c784')
btn_reset   = Button(ax_btn,         'Reset random',    color='#1a1a2e', hovercolor='#2a2a3e')
btn_saddle  = Button(ax_btn_saddle,  'Saddle point IC', color='#2a1a0e', hovercolor='#3a2a1e')
btn_perturb = Button(ax_btn_perturb, 'Perturbation: OFF', color='#1a1a2e', hovercolor='#2a2a3e')
for sl in (sl_K, sl_W, sl_N):
    sl.label.set_color('white')
    sl.valtext.set_color('white')
for btn in (btn_reset, btn_saddle, btn_perturb):
    btn.label.set_color('white')

def reset(event):
    global r, theta, trail_xs, trail_ys, N, K
    N = int(sl_N.val)
    K = sl_K.val
    r, theta = init_particles(N)
    trail_xs = [[rk.real] for rk in r]
    trail_ys = [[rk.imag] for rk in r]
    rebuild_artists()

def saddle_ic(event):
    """
    Set a non-local critical (saddle) point IC.
    Split N particles into two groups: n_plus at theta=0, n_minus at theta=pi.
    Every particle satisfies sin(theta_k - Psi) = 0  with Psi=0,
    so the gradient is exactly zero -> system is stuck.
    But it is UNSTABLE: a tiny perturbation (use the Perturbation button)
    shows the system escaping to the nearest attractor.
    """
    global r, theta, trail_xs, trail_ys, N, K
    N   = int(sl_N.val)
    K   = sl_K.val
    # Choose a non-trivial split: 2/3 at 0, 1/3 at pi
    n_plus  = max(1, round(2 * N / 3))
    n_minus = N - n_plus
    theta = np.array([0.0] * n_plus + [np.pi] * n_minus)
    # Spread positions so trails are visible
    r = np.array([(i - N/2) * 2 + 0j for i in range(N)], dtype=complex)
    trail_xs = [[rk.real] for rk in r]
    trail_ys = [[rk.imag] for rk in r]
    rebuild_artists()
    p = np.mean(np.exp(1j * theta))
    print(f"Saddle IC: {n_plus} at 0, {n_minus} at pi  ->  |p_theta| = {abs(p):.3f}")

def toggle_perturb(event):
    global perturb
    perturb = not perturb
    btn_perturb.label.set_text(f'Perturbation: {"ON " if perturb else "OFF"}')
    btn_perturb.ax.set_facecolor('#0e2a1a' if perturb else '#1a1a2e')

def on_K(val):
    global K
    K = sl_K.val

def on_W(val):
    global omega0
    omega0 = sl_W.val

def on_N(val):
    reset(None)

sl_K.on_changed(on_K)
sl_W.on_changed(on_W)
sl_N.on_changed(on_N)
btn_reset.on_clicked(reset)
btn_saddle.on_clicked(saddle_ic)
btn_perturb.on_clicked(toggle_perturb)

def rebuild_artists():
    """Re-create per-particle artists when N changes."""
    global trail_lines, dots, heading_arrows, phase_dots, colors
    for art in trail_lines + dots + heading_arrows + phase_dots:
        art.remove()
    colors = cm.tab10(np.linspace(0, 1, N))
    trail_lines[:] = [ax.plot([], [], '-', color=colors[k], linewidth=0.8, alpha=0.5)[0]
                      for k in range(N)]
    dots[:] = [ax.plot([], [], 'o', color=colors[k], markersize=7, zorder=5)[0]
               for k in range(N)]
    heading_arrows[:] = []
    for k in range(N):
        arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', color=colors[k], lw=1.5))
        heading_arrows.append(arr)
    phase_dots[:] = [ax_op.plot([], [], 'o', color=colors[k], markersize=5)[0]
                     for k in range(N)]

# ── animation ──────────────────────────────────────────────────────────
def update(frame):
    global r, theta, trail_xs, trail_ys

    u = compute_controls(theta, K, omega0)

    # optional tiny perturbation — reveals saddle instability
    if perturb:
        u += np.random.normal(0, 0.01, size=N)

    # Euler integration
    r = r + np.exp(1j * theta) * dt
    theta = theta + u * dt

    # order parameter: pθ = (1/N) * sum e^(i*theta_k)
    p_theta = np.mean(np.exp(1j * theta))
    p_mag = abs(p_theta)

    for k in range(N):
        trail_xs[k].append(r[k].real)
        trail_ys[k].append(r[k].imag)
        if len(trail_xs[k]) > TRAIL:
            trail_xs[k].pop(0)
            trail_ys[k].pop(0)

        trail_lines[k].set_data(trail_xs[k], trail_ys[k])
        dots[k].set_data([r[k].real], [r[k].imag])

        ex = np.cos(theta[k]) * 1.2
        ey = np.sin(theta[k]) * 1.2
        heading_arrows[k].set_position((r[k].real, r[k].imag))
        heading_arrows[k].xy     = (r[k].real + ex, r[k].imag + ey)
        heading_arrows[k].xytext = (r[k].real,      r[k].imag)

        # phase dot on unit circle
        phase_dots[k].set_data([np.cos(theta[k])], [np.sin(theta[k])])

    # order parameter arrow
    op_arrow.xy     = (p_theta.real, p_theta.imag)
    op_arrow.xytext = (0, 0)

    op_text.set_text(f"|pθ| = {p_mag:.3f}")
    # detect saddle: |u| all near zero but |pθ| not at 0 or 1
    max_u = np.max(np.abs(u))
    at_saddle = max_u < 0.02 and 0.05 < p_mag < 0.95
    if p_mag > 0.95:
        state_str = "SYNCHRONIZED"
    elif p_mag < 0.05:
        state_str = "BALANCED"
    elif at_saddle:
        state_str = "SADDLE POINT"
    else:
        state_str = "transient"

    rho_str = f"ρ₀ = {1/abs(omega0):.2f}" if abs(omega0) > 1e-3 else "ρ₀ = ∞ (straight)"
    info_text.set_text(
        f"N = {N}\n"
        f"K  = {K:+.2f}\n"
        f"ω₀ = {omega0:+.2f}\n"
        f"{rho_str}\n\n"
        f"|pθ| = {p_mag:.3f}\n"
        f"{state_str}\n\n"
        f"max|u_k| = {max_u:.4f}\n\n"
        f"u_k = ω₀ - K/N Σ sin(θk-θj)"
    )

    return trail_lines + dots + [op_arrow, op_text, info_text] + phase_dots

ani = animation.FuncAnimation(
    fig, update, interval=int(dt * 1000),
    blit=False, cache_frame_data=False
)

plt.show()
