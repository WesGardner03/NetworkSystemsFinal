"""
Step 4: Lyapunov landscape  V(r,θ) = κS(r,θ) + U(θ)

Key quantities
──────────────
  p_{mθ}  = (1/N) Σ_k e^(i·m·θ_k)          m-th order parameter
  U_m(θ)  = -(N/2)|p_{mθ}|²                 m-th Fourier phase potential
  S(r,θ)  = (1/2)||P·s||²                   spacing potential
               s_k = e^(iθ_k) − i·ω₀·r_k
               P   = I − (1/N)11ᵀ  (project out mean)

U modes
───────
  U_m         single Fourier mode; min at |p_{mθ}|=1
                 → synchronized/m-clustered state
  U^{(M,N)}  = U_M − 2·U_1  (M > 1),  U_1  (M = 1)
                 min at the (M,N)-pattern:
                 M clusters of N/M particles, cluster phases at 2πj/M

Visualisation panels
────────────────────
  Left   2D heatmap of U(θ₁,θ₂) on T² — exact for the 2-particle case;
         shows the torus landscape for any fixed pair of particles.
  Right  Two 1-D plots along the splay ↔ target interpolation path
         for N particles:
           top    U(θ(t))
           bottom |p_{mθ}(t)| order parameter
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, Button
import matplotlib.cm as cm

# ── default parameters ──────────────────────────────────────────────────
N_init      = 4
m_init      = 1
M_init      = 2
kappa_init  = 1.0
omega0_init = 0.3
mode        = 'Um'          # 'Um'  or  'UMN'
path_target = 'sync'       # 'sync' or 'MN'
RES         = 250           # 2-D grid resolution
NPATH       = 600           # points along 1-D path

# ── potentials ──────────────────────────────────────────────────────────
def order_param(theta, m):
    """p_{mθ} = (1/N) Σ_k e^(i·m·θ_k);  theta shape (..., N)."""
    return np.mean(np.exp(1j * m * theta), axis=-1)


def U_m_pot(theta, m):
    """U_m(θ) = -(N/2)|p_{mθ}|².  Global min when |p_{mθ}|=1."""
    N_loc = theta.shape[-1]
    return -(N_loc / 2.0) * np.abs(order_param(theta, m)) ** 2


def U_MN_pot(theta, M):
    """
    U^{(M,N)} potential:
      M=1  →  U_1            (synchronized state is the attractor)
      M>1  →  U_M − 2·U_1   (raises sync, keeps (M,N)-pattern as global min)

    Verified minima:
      |p_{Mθ}|=1  &  |p_{1θ}|=0  ←  (M,N)-pattern  →  U = -(N/2)
      |p_{Mθ}|=1  &  |p_{1θ}|=1  ←  fully synced    →  U = -(N/2)+N > 0  (M>1)
      |p_{Mθ}|=0  &  |p_{1θ}|=0  ←  splay           →  U = 0
    """
    if M == 1:
        return U_m_pot(theta, 1)
    return U_m_pot(theta, M) - 2.0 * U_m_pot(theta, 1)


def get_U(theta, m, M):
    if mode == 'Um':
        return U_m_pot(theta, m)
    return U_MN_pot(theta, M)


def S_pot(theta, r, omega0):
    """S(r,θ) = (1/2)||P·s||² where s_k = e^(iθ_k) − iω₀r_k."""
    s  = np.exp(1j * theta) - 1j * omega0 * r
    Ps = s - np.mean(s, axis=-1, keepdims=True)
    return 0.5 * np.real(np.sum(Ps * np.conj(Ps), axis=-1))


# ── 2-D grid (always 2-particle slice) ─────────────────────────────────
t1g = np.linspace(0, 2 * np.pi, RES, endpoint=False)
t2g = np.linspace(0, 2 * np.pi, RES, endpoint=False)
T1G, T2G = np.meshgrid(t1g, t2g)
THETA2  = np.stack([T1G, T2G], axis=-1)   # shape (RES, RES, 2)


# ── 1-D parametric path ─────────────────────────────────────────────────
def make_path(N, M, target):
    """
    theta(t) interpolates from splay (t=0) to target (t=1).
    Shape: (NPATH, N).

    Targets:
      'sync'  all θ_k → 0
      'MN'    (M,N)-pattern: θ_k = 2π·(k % M)/M
    """
    t     = np.linspace(0, 1, NPATH)[:, None]
    splay = np.array([2 * np.pi * k / N for k in range(N)])[None, :]
    if target == 'sync':
        dst = np.zeros((1, N))
    else:
        dst = np.array([2 * np.pi * (k % M) / M for k in range(N)])[None, :]
    return (1 - t) * splay + t * dst


# ── figure ───────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 7.5))
fig.patch.set_facecolor('#0d0d1a')

gs = gridspec.GridSpec(2, 2, figure=fig,
                       left=0.06, right=0.98,
                       top=0.92, bottom=0.23,
                       wspace=0.38, hspace=0.50)

ax2d  = fig.add_subplot(gs[:, 0])   # 2-D heatmap  (full height, left column)
ax1d  = fig.add_subplot(gs[0, 1])   # 1-D potential (top-right)
ax_op = fig.add_subplot(gs[1, 1])   # order parameter (bottom-right)

for ax in (ax2d, ax1d, ax_op):
    ax.set_facecolor('#0d0d1a')
    ax.tick_params(colors='#aaa', labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#333')

ax2d.set_xlabel("θ₁", color='#aaa', fontsize=9)
ax2d.set_ylabel("θ₂", color='#aaa', fontsize=9)
ax2d.set_xticks([0, np.pi, 2 * np.pi])
ax2d.set_xticklabels(['0', 'π', '2π'], color='#aaa')
ax2d.set_yticks([0, np.pi, 2 * np.pi])
ax2d.set_yticklabels(['0', 'π', '2π'], color='#aaa')

ax1d.set_xlabel("t   (0 = splay,  1 = target)", color='#aaa', fontsize=8)
ax1d.set_ylabel("U(θ)", color='#aaa', fontsize=9)
ax1d.set_xlim(0, 1)
ax1d.grid(True, color='#ffffff15', linewidth=0.4)

ax_op.set_xlabel("t   (0 = splay,  1 = target)", color='#aaa', fontsize=8)
ax_op.set_ylabel("|p_mθ|", color='#aaa', fontsize=9)
ax_op.set_xlim(0, 1)
ax_op.set_ylim(-0.05, 1.08)
ax_op.grid(True, color='#ffffff15', linewidth=0.4)

# ── 2-D heatmap artists ──────────────────────────────────────────────────
Z2_init = U_m_pot(THETA2, m_init)
im = ax2d.imshow(
    Z2_init,
    extent=[0, 2 * np.pi, 0, 2 * np.pi],
    origin='lower', cmap='RdYlBu_r', aspect='equal',
    interpolation='bilinear'
)
cbar = fig.colorbar(im, ax=ax2d, fraction=0.046, pad=0.04)
cbar.ax.tick_params(colors='#aaa', labelsize=7)
cbar.set_label('U', color='#aaa', fontsize=8)

# contour lines
contour_handle = [ax2d.contour(
    T1G, T2G, Z2_init, levels=8, colors='#ffffff30', linewidths=0.5
)]
min_contour = [ax2d.contour(
    T1G, T2G, Z2_init,
    levels=[Z2_init.min() + 0.05 * (Z2_init.max() - Z2_init.min())],
    colors='white', linewidths=1.2, linestyles='--'
)]

title2d = ax2d.set_title("U(θ₁,θ₂)  — 2-particle slice of T^N",
                          color='white', fontsize=11)

# ── 1-D path artists ─────────────────────────────────────────────────────
t_path = np.linspace(0, 1, NPATH)
line_U,  = ax1d.plot([], [], color='#4fc3f7', linewidth=2, label='U(θ(t))')
line_min = ax1d.axvline(x=0.5, color='gold', linewidth=1.3,
                         linestyle='--', alpha=0.8, label='min U')
ax1d.legend(loc='upper right', fontsize=7, labelcolor='white',
            facecolor='#1a1a2e', edgecolor='#333')

line_op, = ax_op.plot([], [], color='#ffb74d', linewidth=2)
ax_op_title = ax_op.set_title("|p_mθ| along path", color='white', fontsize=10)

t1d_title = ax1d.set_title("U along splay → target  (N particles)",
                            color='white', fontsize=10)

info_text = fig.text(
    0.50, 0.965, '', color='white', fontsize=10,
    ha='center', va='top', fontfamily='monospace'
)

# ── sliders ───────────────────────────────────────────────────────────────
ax_sN = plt.axes([0.06, 0.17, 0.36, 0.025], facecolor='#1a1a2e')
ax_sm = plt.axes([0.06, 0.13, 0.36, 0.025], facecolor='#1a1a2e')
ax_sM = plt.axes([0.06, 0.09, 0.36, 0.025], facecolor='#1a1a2e')
ax_sk = plt.axes([0.55, 0.17, 0.36, 0.025], facecolor='#1a1a2e')
ax_sw = plt.axes([0.55, 0.13, 0.36, 0.025], facecolor='#1a1a2e')

sl_N = Slider(ax_sN, 'N (particles)',  2, 16, valinit=N_init,     valstep=1, color='#81c784')
sl_m = Slider(ax_sm, 'm (harmonic)',   1,  8, valinit=m_init,     valstep=1, color='#4fc3f7')
sl_M = Slider(ax_sM, 'M (clusters)',  1,  8, valinit=M_init,     valstep=1, color='#ffb74d')
sl_k = Slider(ax_sk, 'κ (S weight)',  0,  4, valinit=kappa_init, color='#ce93d8')
sl_w = Slider(ax_sw, 'ω₀',           -1.5, 1.5, valinit=omega0_init, color='#ef9a9a')

for sl in (sl_N, sl_m, sl_M, sl_k, sl_w):
    sl.label.set_color('white')
    sl.valtext.set_color('white')

# dim M slider (inactive in Um mode)
sl_M.label.set_alpha(0.35)
sl_M.valtext.set_alpha(0.35)

# ── buttons ───────────────────────────────────────────────────────────────
ax_bm = plt.axes([0.06, 0.025, 0.18, 0.045], facecolor='#1a2a1a')
ax_bt = plt.axes([0.27, 0.025, 0.20, 0.045], facecolor='#2a1a1a')
ax_br = plt.axes([0.55, 0.025, 0.10, 0.045], facecolor='#1a1a2e')

btn_mode   = Button(ax_bm, 'Mode: U_m',      color='#1a2a1a', hovercolor='#2a3a2a')
btn_target = Button(ax_bt, 'Target: sync',   color='#2a1a1a', hovercolor='#3a2a2a')
btn_reset  = Button(ax_br, 'Reset',          color='#1a1a2e', hovercolor='#2a2a3e')

for btn in (btn_mode, btn_target, btn_reset):
    btn.label.set_color('white')


# ── refresh ───────────────────────────────────────────────────────────────
def refresh(_=None):
    N      = int(sl_N.val)
    m      = int(sl_m.val)
    M      = int(sl_M.val)
    kappa  = sl_k.val
    omega0 = sl_w.val

    # ── 2-D heatmap ───────────────────────────────────────────────────────
    Z2 = get_U(THETA2, m, M)
    im.set_data(Z2)
    im.set_clim(Z2.min(), Z2.max())

    # remove old contours (matplotlib ≥3.8 uses .remove() directly)
    try:
        contour_handle[0].remove()
    except Exception:
        for c in getattr(contour_handle[0], 'collections', []):
            c.remove()
    try:
        min_contour[0].remove()
    except Exception:
        for c in getattr(min_contour[0], 'collections', []):
            c.remove()

    contour_handle[0] = ax2d.contour(
        T1G, T2G, Z2, levels=10, colors='#ffffff25', linewidths=0.5
    )
    thresh = Z2.min() + 0.06 * (Z2.max() - Z2.min() + 1e-9)
    min_contour[0] = ax2d.contour(
        T1G, T2G, Z2, levels=[thresh],
        colors='white', linewidths=1.4, linestyles='--'
    )

    if mode == 'Um':
        t2d = f"U_m(θ₁,θ₂)  m={m}  [2-particle slice of T^N]"
    else:
        t2d = f"U^{{({M},{N})}}(θ₁,θ₂)  [2-particle slice of T^N]"
    title2d.set_text(t2d)

    # ── 1-D path ──────────────────────────────────────────────────────────
    path   = make_path(N, M, path_target)      # (NPATH, N)
    U_path = get_U(path, m, M)

    # spacing term (evaluate on path; positions placed on ideal circles)
    # Put particle k on a circle of radius rho0 centered at origin,
    # equally spaced; tangent heading at each point.
    if abs(omega0) > 1e-4:
        rho0  = 1.0 / abs(omega0)
        phi_k = np.array([2 * np.pi * k / N for k in range(N)])
        r_k   = rho0 * np.exp(1j * phi_k)           # shape (N,)
        # heading = tangent = π/2 + phi_k  (for CCW motion)
        theta_circle = np.pi / 2 + phi_k             # shape (N,)
        # For the path, shift actual theta by the deviation from circle heading
        theta_path = path + theta_circle[None, :]    # broadcast over NPATH
        r_path     = np.broadcast_to(r_k[None, :], (NPATH, N))
        S_path     = S_pot(theta_path, r_path, omega0)
    else:
        S_path = np.zeros(NPATH)

    V_path = kappa * S_path + U_path

    line_U.set_data(t_path, V_path)
    margin = 0.08 * (V_path.max() - V_path.min() + 0.5)
    ax1d.set_ylim(V_path.min() - margin, V_path.max() + margin)

    t_at_min = t_path[np.argmin(V_path)]
    line_min.set_xdata([t_at_min, t_at_min])

    # order parameter |p_mθ| along path (use path theta, ignore S shift)
    op_path = np.abs(order_param(path, m))
    line_op.set_data(t_path, op_path)

    # axis labels
    if mode == 'Um':
        y1d_label = f"V = κS + U_m  (m={m})"
    else:
        y1d_label = f"V = κS + U^{{({M},{N})}}"
    ax1d.set_ylabel(y1d_label, color='#aaa', fontsize=8)
    ax_op.set_ylabel(f"|p_{{{m}}}θ|", color='#aaa', fontsize=9)

    t1d_title.set_text(
        f"V = κS + U  along  splay → {path_target}  path  (N={N})"
    )

    # info text
    if mode == 'Um':
        mode_str = f"U_m   m={m}   min at |p_mθ|=1 → {m}-cluster state"
        eq_str   = f"U_m = −(N/2)|p_{{mθ}}|²"
    else:
        if M == 1:
            eq_str = "U^(1,N) = U_1"
        else:
            eq_str = f"U^(M,N) = U_M − 2·U_1   min at (M,N)-pattern"
        mode_str = f"U^{{({M},{N})}}   min at {M}-cluster / {N//max(M,1)} per cluster"

    min_V   = V_path.min()
    info_text.set_text(
        f"Mode: {mode_str}   |   κ={kappa:.2f}  ω₀={omega0:+.2f}\n"
        f"{eq_str}   |   min(V) = {min_V:.3f}"
    )

    fig.canvas.draw_idle()


# ── button callbacks ──────────────────────────────────────────────────────
def toggle_mode(event):
    global mode
    mode = 'UMN' if mode == 'Um' else 'Um'
    btn_mode.label.set_text('Mode: U^(M,N)' if mode == 'UMN' else 'Mode: U_m')
    # dim/undim sliders
    alpha_m = 0.35 if mode == 'UMN' else 1.0
    alpha_M = 1.0  if mode == 'UMN' else 0.35
    sl_m.label.set_alpha(alpha_m);  sl_m.valtext.set_alpha(alpha_m)
    sl_M.label.set_alpha(alpha_M);  sl_M.valtext.set_alpha(alpha_M)
    refresh()


def toggle_target(event):
    global path_target
    path_target = 'MN' if path_target == 'sync' else 'sync'
    btn_target.label.set_text(
        'Target: (M,N)' if path_target == 'MN' else 'Target: sync'
    )
    refresh()


def reset(event):
    sl_N.reset(); sl_m.reset(); sl_M.reset()
    sl_k.reset(); sl_w.reset()
    refresh()


btn_mode.on_clicked(toggle_mode)
btn_target.on_clicked(toggle_target)
btn_reset.on_clicked(reset)

for sl in (sl_N, sl_m, sl_M, sl_k, sl_w):
    sl.on_changed(refresh)

# ── initial draw ──────────────────────────────────────────────────────────
refresh()
plt.show()
