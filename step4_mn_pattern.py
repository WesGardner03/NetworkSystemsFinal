"""
Step 4: (M,N)-pattern circular formation — eq. (37)

  Particle model (eq. 1):
    ṙ_k = e^{iθ_k}
    θ̇_k = u_k

  Control law (eq. 37):
    u_k = ω₀(1 + κ<r̃_k, ṙ_k>) - ∂(U^{M,N} - κU₁)/∂θ_k

  Phase potential:
    U^{M,N} = Σ_{m=1}^{M} K_m * U_m
    U_m     = (N/2)|p_mθ|²
    p_mθ    = (1/(mN)) Σ_k e^{imθ_k}       ← mth complex order parameter

  Gradient:
    ∂U_m/∂θ_k = <p_mθ, i·e^{imθ_k}>
               = -(1/(mN)) Σ_j sin(m(θ_k - θ_j))

  Sign rule (Theorem 6):
    K_m = +K   for m = 1,...,M-1   (suppress sub-harmonic clustering)
    K_M = -K   (K > 0)             (attract M-cluster synchrony)

  Result: N particles on a circle arranged in M equal clusters of N/M each.
  Requires M divides N.

Order parameters at convergence:
    |p_mθ| = 0     for m = 1,...,M-1   (sub-harmonics balanced)
    |p_Mθ| = 1/M                        (M clusters synchronized)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import matplotlib.cm as cm

# ── parameters ─────────────────────────────────────────────────────────
N      = 12
M      = 3      # cluster count — should divide N
K_mag  = 1.0    # gain magnitude; sign is set automatically per Theorem 6
kappa  = 1.0    # spacing gain (κ > 0)
omega0 = 0.3    # angular velocity (ω₀ ≠ 0 for circular orbit, radius ρ = 1/|ω₀|)
dt     = 0.05
TRAIL  = 300

# ── math helpers ───────────────────────────────────────────────────────
def order_param(theta, m):
    """p_mθ = (1/(mN)) Σ_k e^{imθ_k}"""
    return np.mean(np.exp(1j * m * theta)) / m

def grad_Um(theta, m):
    """∂U_m/∂θ_k = Re(conj(p_mθ) · i · e^{imθ_k})  — shape (N,)"""
    pm = order_param(theta, m)
    return np.real(np.conj(pm) * 1j * np.exp(1j * m * theta))

def Km_vector(M, K_mag):
    """K_m = +K_mag for m < M, K_M = -K_mag"""
    Km = np.full(M, K_mag, dtype=float)
    Km[-1] = -K_mag
    return Km

def compute_controls(r, theta, M, K_mag, kappa, omega0):
    """Eq. (37): u_k = ω₀(1+κ<r̃_k,ṙ_k>) - ∂(U^{M,N} - κU₁)/∂θ_k"""
    R       = np.mean(r)
    r_tilde = r - R
    rdot    = np.exp(1j * theta)
    inner   = np.real(np.conj(r_tilde) * rdot)   # <r̃_k, ṙ_k>

    Km = Km_vector(M, K_mag)

    # phase term: -∂U^{M,N}/∂θ + κ·∂U₁/∂θ
    phase = np.zeros(len(theta))
    for m in range(1, M + 1):
        phase -= Km[m - 1] * grad_Um(theta, m)
    phase += kappa * grad_Um(theta, 1)

    return omega0 * (1.0 + kappa * inner) + phase

# ── initial state ──────────────────────────────────────────────────────
def init_particles(N, spread=4.0):
    r     = (np.random.rand(N) - 0.5) * spread + 1j * (np.random.rand(N) - 0.5) * spread
    theta = np.random.uniform(0, 2 * np.pi, N)
    return r, theta

np.random.seed(42)
r, theta = init_particles(N)
colors   = cm.tab10(np.linspace(0, 1, N))
trail_xs = [[rk.real] for rk in r]
trail_ys = [[rk.imag] for rk in r]

# ── figure layout ──────────────────────────────────────────────────────
fig = plt.figure(figsize=(10, 8))
fig.patch.set_facecolor('#0d0d1a')
plt.subplots_adjust(bottom=0.22, right=0.71)

ax = fig.add_axes([0.07, 0.22, 0.60, 0.73])
ax.set_facecolor('#0d0d1a')
ax.set_xlim(-14, 14)
ax.set_ylim(-14, 14)
ax.set_aspect('equal')
ax.grid(True, color='#ffffff12', linewidth=0.5)
ax.set_title("(M,N)-pattern circular formation — eq. (37)", color='white', fontsize=13)
ax.tick_params(colors='#aaa')
for sp in ax.spines.values():
    sp.set_edgecolor('#333')

# phase inset — unit circle
ax_op = fig.add_axes([0.73, 0.60, 0.24, 0.36])
ax_op.set_facecolor('#0d0d1a')
ax_op.set_xlim(-1.4, 1.4)
ax_op.set_ylim(-1.4, 1.4)
ax_op.set_aspect('equal')
ax_op.set_title("phases  e^{iθ}", color='white', fontsize=9)
ax_op.tick_params(colors='#aaa', labelsize=7)
for sp in ax_op.spines.values():
    sp.set_edgecolor('#333')
ax_op.add_patch(plt.Circle((0, 0), 1, fill=False, color='#444', linewidth=1))

# order-parameter bar inset
ax_bar = fig.add_axes([0.73, 0.24, 0.24, 0.28])
ax_bar.set_facecolor('#0d0d1a')
ax_bar.set_title("|p_mθ|", color='white', fontsize=9)
ax_bar.tick_params(colors='#aaa', labelsize=7)
ax_bar.set_ylim(0, 1)
for sp in ax_bar.spines.values():
    sp.set_edgecolor('#333')

info_text = fig.text(0.73, 0.21, '', color='white', fontsize=8,
                     va='top', fontfamily='monospace')

# ── artists ────────────────────────────────────────────────────────────
trail_lines    = [ax.plot([], [], '-', color=colors[k], lw=0.8, alpha=0.45)[0] for k in range(N)]
dots           = [ax.plot([], [], 'o', color=colors[k], ms=7, zorder=5)[0]    for k in range(N)]
heading_arrows = []
for k in range(N):
    arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle='->', color=colors[k], lw=1.5))
    heading_arrows.append(arr)

center_dots  = [ax.plot([], [], 'o', color=colors[k], ms=4, alpha=0.3, zorder=3)[0] for k in range(N)]
center_lines = [ax.plot([], [], '--', color=colors[k], lw=0.8, alpha=0.3, zorder=3)[0] for k in range(N)]

phase_dots = [ax_op.plot([], [], 'o', color=colors[k], ms=5)[0] for k in range(N)]
op_arrow   = ax_op.annotate('', xy=(0, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='white', lw=2))
op_text    = ax_op.text(0, -1.35, '', color='white', fontsize=7,
                        ha='center', fontfamily='monospace')

bar_rects  = ax_bar.bar(range(1, M + 1), np.zeros(M),
                        color='#4fc3f7', edgecolor='#0d0d1a', width=0.6)
bar_target_lines = []

# ── sliders & buttons ──────────────────────────────────────────────────
ax_M   = plt.axes([0.09, 0.17, 0.57, 0.025], facecolor='#1a1a2e')
ax_K   = plt.axes([0.09, 0.13, 0.57, 0.025], facecolor='#1a1a2e')
ax_kap = plt.axes([0.09, 0.09, 0.57, 0.025], facecolor='#1a1a2e')
ax_W   = plt.axes([0.09, 0.05, 0.57, 0.025], facecolor='#1a1a2e')
ax_N_s = plt.axes([0.09, 0.01, 0.30, 0.025], facecolor='#1a1a2e')
ax_btn = plt.axes([0.41, 0.01, 0.12, 0.025], facecolor='#1a1a2e')
ax_ic  = plt.axes([0.55, 0.01, 0.13, 0.025], facecolor='#1a2a1a')

sl_M   = Slider(ax_M,   'M (clusters)',   1,    12,   valinit=M,     valstep=1, color='#f48fb1')
sl_K   = Slider(ax_K,   'K (gain)',       0.05, 4.0,  valinit=K_mag,           color='#4fc3f7')
sl_kap = Slider(ax_kap, 'κ (spacing)',    0.05, 4.0,  valinit=kappa,           color='#ffb74d')
sl_W   = Slider(ax_W,   'ω₀ (rotation)', -1.5, 1.5,  valinit=omega0,          color='#ce93d8')
sl_N   = Slider(ax_N_s, 'N (particles)',  2,    24,   valinit=N,     valstep=1, color='#81c784')

btn_reset = Button(ax_btn, 'Reset',        color='#1a1a2e', hovercolor='#2a2a3e')
btn_ideal = Button(ax_ic,  'Ideal IC',     color='#1a2a1a', hovercolor='#2a3a2a')
for sl in (sl_M, sl_K, sl_kap, sl_W, sl_N):
    sl.label.set_color('white')
    sl.valtext.set_color('white')
for btn in (btn_reset, btn_ideal):
    btn.label.set_color('white')

# ── rebuild when N or M changes ────────────────────────────────────────
def rebuild_artists():
    global trail_lines, dots, heading_arrows, phase_dots, colors
    global center_dots, center_lines, bar_rects, bar_target_lines

    for art in trail_lines + dots + heading_arrows + phase_dots + center_dots + center_lines:
        art.remove()
    for rect in bar_rects:
        rect.remove()
    for ln in bar_target_lines:
        ln.remove()
    bar_target_lines.clear()

    colors = cm.tab10(np.linspace(0, 1, N))
    trail_lines[:]    = [ax.plot([], [], '-', color=colors[k], lw=0.8, alpha=0.45)[0] for k in range(N)]
    dots[:]           = [ax.plot([], [], 'o', color=colors[k], ms=7, zorder=5)[0]    for k in range(N)]
    heading_arrows[:] = []
    for k in range(N):
        arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', color=colors[k], lw=1.5))
        heading_arrows.append(arr)
    center_dots[:]  = [ax.plot([], [], 'o', color=colors[k], ms=4, alpha=0.3, zorder=3)[0] for k in range(N)]
    center_lines[:] = [ax.plot([], [], '--', color=colors[k], lw=0.8, alpha=0.3, zorder=3)[0] for k in range(N)]
    phase_dots[:]   = [ax_op.plot([], [], 'o', color=colors[k], ms=5)[0] for k in range(N)]

    # bar chart
    ax_bar.cla()
    ax_bar.set_facecolor('#0d0d1a')
    ax_bar.set_title("|p_mθ|", color='white', fontsize=9)
    ax_bar.tick_params(colors='#aaa', labelsize=7)
    ax_bar.set_ylim(0, 1)
    for sp in ax_bar.spines.values():
        sp.set_edgecolor('#333')
    ax_bar.set_xticks(range(1, M + 1))
    ax_bar.set_xticklabels([f"m={m}" for m in range(1, M + 1)], color='#aaa', fontsize=6)

    # target dashed lines: 0 for m<M, 1/M for m=M
    for m in range(1, M + 1):
        target = 1.0 / M if m == M else 0.0
        ln = ax_bar.axhline(target, color='#ff7043', lw=1, linestyle='--', alpha=0.7,
                            xmin=(m - 1) / M, xmax=m / M)
        bar_target_lines.append(ln)

    new_bars = ax_bar.bar(range(1, M + 1), np.zeros(M),
                          color='#4fc3f7', edgecolor='#0d0d1a', width=0.6)
    bar_rects[:] = list(new_bars)

def reset(event):
    global r, theta, trail_xs, trail_ys, N, M, K_mag, kappa, omega0
    N      = int(sl_N.val)
    M      = max(1, min(int(sl_M.val), N))
    K_mag  = sl_K.val
    kappa  = sl_kap.val
    omega0 = sl_W.val
    r, theta = init_particles(N)
    trail_xs[:] = [[rk.real] for rk in r]
    trail_ys[:] = [[rk.imag] for rk in r]
    rebuild_artists()

def ideal_ic(event):
    """Start near the target (M,N)-pattern on a circle — reveals fast convergence."""
    global r, theta, trail_xs, trail_ys, N, M
    N = int(sl_N.val)
    M = max(1, min(int(sl_M.val), N))
    rho = 1.0 / abs(omega0) if abs(omega0) > 1e-3 else 3.0
    # Arrange N particles in M clusters: small noise around ideal phases
    ideal_theta = np.array([2 * np.pi * (k % M) / M for k in range(N)])
    theta_ic = ideal_theta + np.random.randn(N) * 0.15
    # Place on circle
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    r_ic = rho * np.exp(1j * phi)
    global r, theta, trail_xs, trail_ys
    r, theta = r_ic, theta_ic
    trail_xs[:] = [[rk.real] for rk in r]
    trail_ys[:] = [[rk.imag] for rk in r]
    rebuild_artists()

def on_M(val):   global M;      M      = max(1, min(int(sl_M.val), N)); rebuild_artists()
def on_K(val):   global K_mag;  K_mag  = sl_K.val
def on_kap(val): global kappa;  kappa  = sl_kap.val
def on_W(val):   global omega0; omega0 = sl_W.val
def on_N(val):   reset(None)

sl_M.on_changed(on_M)
sl_K.on_changed(on_K)
sl_kap.on_changed(on_kap)
sl_W.on_changed(on_W)
sl_N.on_changed(on_N)
btn_reset.on_clicked(reset)
btn_ideal.on_clicked(ideal_ic)

# ── animation ──────────────────────────────────────────────────────────
def update(frame):
    global r, theta, trail_xs, trail_ys

    if abs(omega0) < 1e-4:
        u = np.zeros(N)
    else:
        u = compute_controls(r, theta, M, K_mag, kappa, omega0)

    r     = r     + np.exp(1j * theta) * dt
    theta = theta + u * dt

    # circle centers: c_k = r_k + (i/ω₀)·e^{iθ_k}
    if abs(omega0) > 1e-4:
        c = r + (1j / omega0) * np.exp(1j * theta)
    else:
        c = np.zeros(N, dtype=complex)

    # order parameters for m = 1,...,M
    pms = [order_param(theta, m) for m in range(1, M + 1)]
    pm_mags = [abs(p) for p in pms]
    p1  = pms[0] * 1   # p_1θ = mean(e^{iθ})/1  → already scaled

    for k in range(N):
        trail_xs[k].append(r[k].real)
        trail_ys[k].append(r[k].imag)
        if len(trail_xs[k]) > TRAIL:
            trail_xs[k].pop(0); trail_ys[k].pop(0)

        trail_lines[k].set_data(trail_xs[k], trail_ys[k])
        dots[k].set_data([r[k].real], [r[k].imag])

        ex, ey = np.cos(theta[k]) * 1.2, np.sin(theta[k]) * 1.2
        heading_arrows[k].set_position((r[k].real, r[k].imag))
        heading_arrows[k].xy     = (r[k].real + ex, r[k].imag + ey)
        heading_arrows[k].xytext = (r[k].real,      r[k].imag)

        phase_dots[k].set_data([np.cos(theta[k])], [np.sin(theta[k])])
        center_dots[k].set_data([c[k].real], [c[k].imag])
        center_lines[k].set_data([r[k].real, c[k].real], [r[k].imag, c[k].imag])

    # order parameter arrow (p_1θ scaled to unit circle)
    p1_disp = np.mean(np.exp(1j * theta))   # unscaled, for display arrow
    op_arrow.xy     = (p1_disp.real, p1_disp.imag)
    op_arrow.xytext = (0, 0)
    op_text.set_text(f"|p₁| = {abs(p1_disp):.3f}")

    # bar chart
    for i, rect in enumerate(bar_rects):
        rect.set_height(min(pm_mags[i], 1.0))

    # diagnose state
    target_pM = 1.0 / M
    at_pattern = (pm_mags[-1] > 0.9 * target_pM and
                  all(pm_mags[i] < 0.1 for i in range(M - 1)))
    if at_pattern:
        state = f"({M},{N})-PATTERN ✓"
    elif abs(np.mean(np.exp(1j * theta))) > 0.9:
        state = "SYNCHRONIZED"
    else:
        state = "transient..."

    Km = Km_vector(M, K_mag)
    km_str = "  ".join([f"K{m}={Km[m-1]:+.1f}" for m in range(1, M+1)])
    divides = "✓" if N % M == 0 else f"✗ (N/M={N/M:.1f})"
    rho_str = f"ρ₀ = {1/abs(omega0):.2f}" if abs(omega0) > 1e-3 else "ω₀ = 0"

    info_text.set_text(
        f"N={N}  M={M}  N÷M {divides}\n"
        f"κ={kappa:.2f}  ω₀={omega0:+.2f}\n"
        f"{rho_str}\n"
        f"{km_str}\n\n"
        f"|p_mθ| targets:\n"
        f"  m<M  → 0\n"
        f"  m=M  → {target_pM:.3f}\n\n"
        f"{state}"
    )

    return (trail_lines + dots + center_dots + center_lines +
            [op_arrow, op_text, info_text] + phase_dots + list(bar_rects))

ani = animation.FuncAnimation(
    fig, update, interval=int(dt * 1000),
    blit=False, cache_frame_data=False
)

plt.show()
