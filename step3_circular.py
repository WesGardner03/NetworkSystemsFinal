"""
Step 3: Circular formation control (all-to-all paper)

Eq. (17) — spacing only:
  u_k = kappa * dU1/dtheta_k  +  omega0 * (1 + kappa * <r̃_k, ṙ_k>)

Eq. (19) with U = K*U1 — spacing + phase arrangement:
  u_k = omega0 * (1 + kappa * <r̃_k, ṙ_k>)  -  (K - kappa) * dU1/dtheta_k

  K < 0  ->  headings synchronize  (particles clump on circle)
  K > 0  ->  headings balance      (particles splay evenly on circle)

In both cases dU1/dtheta_k = -(1/N) * sum_j sin(theta_k - theta_j).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import matplotlib.cm as cm

# ── parameters ─────────────────────────────────────────────────────────
N      = 6      # number of particles
dt     = 0.05   # time step
TRAIL  = 300    # particle trail length

# ── control laws ───────────────────────────────────────────────────────
def _base_terms(r, theta):
    """Shared quantities used by both control laws."""
    N       = len(theta)
    R       = np.mean(r)
    r_tilde = r - R
    rdot    = np.exp(1j * theta)
    dU1     = np.array([-(1/N) * np.sum(np.sin(theta[k] - theta)) for k in range(N)])
    inner   = np.real(np.conj(r_tilde) * rdot)
    return dU1, inner


def compute_controls_17(r, theta, kappa, omega0):
    """
    Eq. (17) — spacing control only.
      u_k = kappa * dU1/dtheta_k  +  omega0 * (1 + kappa * <r̃_k, ṙ_k>)
    """
    dU1, inner = _base_terms(r, theta)
    return kappa * dU1 + omega0 * (1.0 + kappa * inner)


def compute_controls_19(r, theta, kappa, K, omega0):
    """
    Eq. (19) with U = K*U1 — spacing + phase arrangement.
      u_k = omega0*(1 + kappa*<r̃_k,ṙ_k>) - (K - kappa)*dU1/dtheta_k

    K < 0  ->  phase synchronization on the circle (clump)
    K > 0  ->  phase balancing on the circle (splay)
    """
    dU1, inner = _base_terms(r, theta)
    return omega0 * (1.0 + kappa * inner) - (K - kappa) * dU1

# ── initial state ──────────────────────────────────────────────────────
def init_particles(N, spread=5.0):
    r     = (np.random.rand(N) - 0.5) * spread + 1j * (np.random.rand(N) - 0.5) * spread
    theta = np.random.uniform(0, 2 * np.pi, N)
    return r, theta

np.random.seed(42)
r, theta = init_particles(N)
kappa  = 1.0
K      = 1.0    # phase gain for eq. (19); K>0 → splay, K<0 → sync
omega0 = 0.3
mode   = 17     # active control law: 17 or 19

colors   = cm.tab10(np.linspace(0, 1, N))
trail_xs = [[rk.real] for rk in r]
trail_ys = [[rk.imag] for rk in r]

# ── figure ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(9, 8))
fig.patch.set_facecolor('#0d0d1a')
plt.subplots_adjust(bottom=0.20, right=0.72)

ax = fig.add_axes([0.08, 0.20, 0.60, 0.74])
ax.set_facecolor('#0d0d1a')
ax.set_xlim(-14, 14)
ax.set_ylim(-14, 14)
ax.set_aspect('equal')
ax.grid(True, color='#ffffff15', linewidth=0.5)
ax.set_title("Circular formation — eq. (17)", color='white', fontsize=13)
ax.tick_params(colors='#aaa')
for spine in ax.spines.values():
    spine.set_edgecolor('#333')

# phase inset (unit circle)
ax_op = fig.add_axes([0.74, 0.55, 0.22, 0.38])
ax_op.set_facecolor('#0d0d1a')
ax_op.set_xlim(-1.4, 1.4)
ax_op.set_ylim(-1.4, 1.4)
ax_op.set_aspect('equal')
ax_op.set_title("|pθ|", color='white', fontsize=10)
ax_op.tick_params(colors='#aaa', labelsize=7)
for spine in ax_op.spines.values():
    spine.set_edgecolor('#333')
ax_op.add_patch(plt.Circle((0, 0), 1, fill=False, color='#444', linewidth=1))


# ── artists ────────────────────────────────────────────────────────────
trail_lines = [ax.plot([], [], '-', color=colors[k], linewidth=0.8, alpha=0.45)[0]
               for k in range(N)]
dots        = [ax.plot([], [], 'o', color=colors[k], markersize=7, zorder=5)[0]
               for k in range(N)]
heading_arrows = []
for k in range(N):
    arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle='->', color=colors[k], lw=1.5))
    heading_arrows.append(arr)

# per-particle circle centers c_k and dashed connector lines
center_dots  = [ax.plot([], [], 'o', color=colors[k], markersize=5,
                        alpha=0.35, zorder=3)[0] for k in range(N)]
center_lines = [ax.plot([], [], '--', color=colors[k], linewidth=0.9,
                        alpha=0.35, zorder=3)[0] for k in range(N)]

# phase inset artists
op_arrow  = ax_op.annotate('', xy=(0, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='white', lw=2))
phase_dots = [ax_op.plot([], [], 'o', color=colors[k], markersize=5)[0]
              for k in range(N)]
op_text   = ax_op.text(0, -1.3, '', color='white', fontsize=8,
                       ha='center', va='top', fontfamily='monospace')


info_text = fig.text(0.74, 0.50, '', color='white', fontsize=9,
                     va='top', fontfamily='monospace')

# ── sliders & buttons ──────────────────────────────────────────────────
ax_kap  = plt.axes([0.10, 0.16, 0.58, 0.025], facecolor='#1a1a2e')
ax_K    = plt.axes([0.10, 0.12, 0.58, 0.025], facecolor='#1a1a2e')
ax_W    = plt.axes([0.10, 0.08, 0.58, 0.025], facecolor='#1a1a2e')
ax_N    = plt.axes([0.10, 0.04, 0.58, 0.025], facecolor='#1a1a2e')
ax_btn      = plt.axes([0.10, 0.005, 0.13, 0.03], facecolor='#1a1a2e')
ax_btn_mode = plt.axes([0.25, 0.005, 0.22, 0.03], facecolor='#1a2a1a')

sl_kap = Slider(ax_kap, 'κ (spacing)',   0.05, 6.0,  valinit=kappa,  color='#ffb74d')
sl_K   = Slider(ax_K,   'K (phase)',    -2.0,  2.0,  valinit=K,      color='#4fc3f7')
sl_W   = Slider(ax_W,   'ω₀ (rotation)', -1.5, 1.5,  valinit=omega0, color='#ce93d8')
sl_N   = Slider(ax_N,   'N (particles)',  2,   20,    valinit=N, valstep=1, color='#81c784')
btn_reset = Button(ax_btn,      'Reset',          color='#1a1a2e', hovercolor='#2a2a3e')
btn_mode  = Button(ax_btn_mode, 'Mode: eq. (17)', color='#1a2a1a', hovercolor='#2a3a2a')

for sl in (sl_kap, sl_K, sl_W, sl_N):
    sl.label.set_color('white')
    sl.valtext.set_color('white')
# grey out K slider until eq.(19) is active
sl_K.label.set_alpha(0.35)
sl_K.valtext.set_alpha(0.35)
ax_K.set_alpha(0.35)

for btn in (btn_reset, btn_mode):
    btn.label.set_color('white')

def reset(event):
    global r, theta, trail_xs, trail_ys, N, kappa, K, omega0
    N      = int(sl_N.val)
    kappa  = sl_kap.val
    K      = sl_K.val
    omega0 = sl_W.val
    r, theta = init_particles(N)
    trail_xs = [[rk.real] for rk in r]
    trail_ys = [[rk.imag] for rk in r]
    rebuild_artists()

def toggle_mode(event):
    global mode
    mode = 19 if mode == 17 else 17
    label = 'Mode: eq. (19)' if mode == 19 else 'Mode: eq. (17)'
    btn_mode.label.set_text(label)
    # visually enable/disable K slider
    alpha = 1.0 if mode == 19 else 0.35
    sl_K.label.set_alpha(alpha)
    sl_K.valtext.set_alpha(alpha)

def on_kap(val): global kappa; kappa = sl_kap.val
def on_K(val):   global K;     K     = sl_K.val
def on_W(val):   global omega0; omega0 = sl_W.val
def on_N(val):   reset(None)

sl_kap.on_changed(on_kap)
sl_K.on_changed(on_K)
sl_W.on_changed(on_W)
sl_N.on_changed(on_N)
btn_reset.on_clicked(reset)
btn_mode.on_clicked(toggle_mode)

def rebuild_artists():
    global trail_lines, dots, heading_arrows, phase_dots, center_dots, center_lines, colors
    for art in trail_lines + dots + heading_arrows + phase_dots + center_dots + center_lines:
        art.remove()
    colors = cm.tab10(np.linspace(0, 1, N))
    trail_lines[:] = [ax.plot([], [], '-', color=colors[k], linewidth=0.8, alpha=0.45)[0]
                      for k in range(N)]
    dots[:] = [ax.plot([], [], 'o', color=colors[k], markersize=7, zorder=5)[0]
               for k in range(N)]
    heading_arrows[:] = []
    for k in range(N):
        arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', color=colors[k], lw=1.5))
        heading_arrows.append(arr)
    phase_dots[:]   = [ax_op.plot([], [], 'o', color=colors[k], markersize=5)[0]
                       for k in range(N)]
    center_dots[:]  = [ax.plot([], [], 'o', color=colors[k], markersize=5,
                               alpha=0.35, zorder=3)[0] for k in range(N)]
    center_lines[:] = [ax.plot([], [], '--', color=colors[k], linewidth=0.9,
                               alpha=0.35, zorder=3)[0] for k in range(N)]

# ── animation ──────────────────────────────────────────────────────────
def update(frame):
    global r, theta, trail_xs, trail_ys

    if abs(omega0) < 1e-4:
        u = np.zeros(N)
    elif mode == 19:
        u = compute_controls_19(r, theta, kappa, K, omega0)
    else:
        u = compute_controls_17(r, theta, kappa, omega0)

    r     = r     + np.exp(1j * theta) * dt
    theta = theta + u * dt

    # instantaneous circle centers: c_k = r_k + (i / omega0) * e^(i*theta_k)
    if abs(omega0) > 1e-4:
        c = r + (1j / omega0) * np.exp(1j * theta)
        c_spread = np.std(np.abs(c - np.mean(c)))
    else:
        c = np.zeros(N, dtype=complex)
        c_spread = float('nan')


    # order parameter
    p_theta = np.mean(np.exp(1j * theta))
    p_mag   = abs(p_theta)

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

        phase_dots[k].set_data([np.cos(theta[k])], [np.sin(theta[k])])

        # circle center dot + dashed connector
        center_dots[k].set_data([c[k].real], [c[k].imag])
        center_lines[k].set_data([r[k].real, c[k].real], [r[k].imag, c[k].imag])


    # phase inset
    op_arrow.xy     = (p_theta.real, p_theta.imag)
    op_arrow.xytext = (0, 0)
    op_text.set_text(f"|pθ| = {p_mag:.3f}")

    rho_str   = f"ρ₀ = {1/abs(omega0):.2f}" if abs(omega0) > 1e-3 else "ω₀ = 0 (no circle)"
    phase_str = "SYNCHRONIZED" if p_mag > 0.9 else "BALANCED" if p_mag < 0.1 else "transient"

    if mode == 17:
        law_str = "u_k = κ·∂U₁/∂θk\n    + ω₀(1+κ<r̃k,ṙk>)"
        K_str   = ""
    else:
        law_str = "u_k = ω₀(1+κ<r̃k,ṙk>)\n    − (K−κ)·∂U₁/∂θk"
        K_str   = f"K  = {K:+.2f}\n"

    info_text.set_text(
        f"eq. ({mode})  N={N}\n"
        f"κ  = {kappa:.2f}\n"
        f"{K_str}"
        f"ω₀ = {omega0:+.2f}\n"
        f"{rho_str}\n\n"
        f"|c spread| = {c_spread:.3f}\n\n"
        f"|pθ| = {p_mag:.3f}\n"
        f"{phase_str}\n\n"
        f"{law_str}"
    )

    return (trail_lines + dots + center_dots + center_lines +
            [op_arrow, op_text, info_text] + phase_dots)

ani = animation.FuncAnimation(
    fig, update, interval=int(dt * 1000),
    blit=False, cache_frame_data=False
)

plt.show()
