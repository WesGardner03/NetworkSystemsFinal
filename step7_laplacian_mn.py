"""
Step 7: Laplacian (M,N)-pattern circular formation with interactive graph editor

  Click edges in the graph panel to toggle connections on/off.
  Presets: Ring, Complete, Clear.

  Graph-adapted phase potentials (eq. 7):
    W_m(θ) = (1/(2m² d_max)) <e^{imθ}, L e^{imθ}>

  Combined Lyapunov function (eq. 24):
    V(s,θ) = −K·Q_L(s) − Σ_{m=1}^{M} K_m·W_m(θ)

  Control law (eq. 27):
    u_k = ω₀ + (K/d_max)<L_k s, ie^{iθ_k}> + Σ_m K_m ∂W_m/∂θ_k

  Gain rule (Theorem 7):
    K_m > 0  for m = 1,...,M−1
    K_M < −Σ_{m=1}^{M−1} K_m
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import matplotlib.cm as cm
from matplotlib.patches import Circle as MplCircle

# ── parameters ─────────────────────────────────────────────────────────
N      = 12
M      = 3
K_sp   = -1.0
K_mag  = 1.0
omega0 = 0.3
dt     = 0.05
TRAIL  = 300

# ── graph helpers ──────────────────────────────────────────────────────
def build_laplacian(A):
    return np.diag(A.sum(axis=1)) - A

def make_ring(N):
    A = np.zeros((N, N))
    for k in range(N):
        A[k, (k+1) % N] = 1.0
        A[k, (k-1) % N] = 1.0
    return A

def make_complete(N):
    return np.ones((N, N)) - np.eye(N)

def graph_connected(A):
    n = A.shape[0]
    if n <= 1:
        return True
    vis = {0}
    stk = [0]
    while stk:
        nd = stk.pop()
        for j in range(n):
            if A[nd, j] > 0 and j not in vis:
                vis.add(j)
                stk.append(j)
    return len(vis) == n

def node_pos(N):
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False) - np.pi / 2
    return np.cos(ang), np.sin(ang)

def edge_pairs(N):
    return [(k, j) for k in range(N) for j in range(k + 1, N)]

def pt_seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    denom = dx * dx + dy * dy
    if denom < 1e-15:
        return np.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / denom))
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

# ── math helpers ───────────────────────────────────────────────────────
def order_param(theta, m):
    return np.mean(np.exp(1j * m * theta)) / m

def Km_vector(M, K_mag):
    Km = np.full(M, K_mag, dtype=float)
    Km[-1] = -K_mag
    return Km

def compute_s(r, theta, omega0):
    return np.exp(1j * theta) - 1j * omega0 * r

def compute_controls(r, theta, L, d_max, K_sp, M, K_mag, omega0):
    """
    u_k = ω₀ + (K_sp/d_max)<L_k s, ie^{iθ_k}> + Σ_m K_m ∂W_m/∂θ_k
    """
    N = len(theta)
    s = compute_s(r, theta, omega0)
    Ls = L @ s
    eith = np.exp(1j * theta)

    Km = Km_vector(M, K_mag)

    u = np.zeros(N)
    for k in range(N):
        spacing = (K_sp / d_max) * np.real(np.conj(Ls[k]) * 1j * eith[k])
        phase = 0.0
        for m_idx in range(M):
            m = m_idx + 1
            eimth = np.exp(1j * m * theta)
            Leimth_k = L[k] @ eimth
            phase += (Km[m_idx] / (m * d_max)) * np.real(np.conj(Leimth_k) * 1j * eimth[k])
        u[k] = omega0 + spacing + phase
    return u

# ── initial state ──────────────────────────────────────────────────────
def init_particles(N, spread=4.0):
    r     = (np.random.rand(N) - 0.5) * spread + 1j * (np.random.rand(N) - 0.5) * spread
    theta = np.random.uniform(0, 2 * np.pi, N)
    return r, theta

np.random.seed(42)
r, theta = init_particles(N)

A     = make_ring(N)
L     = build_laplacian(A)
edges = edge_pairs(N)
gx, gy = node_pos(N)

colors   = cm.tab10(np.linspace(0, 1, N))
trail_xs = [[rk.real] for rk in r]
trail_ys = [[rk.imag] for rk in r]

# ── figure layout ──────────────────────────────────────────────────────
fig = plt.figure(figsize=(10, 8))
fig.patch.set_facecolor('#0d0d1a')
plt.subplots_adjust(bottom=0.25)

ax = fig.add_axes([0.05, 0.25, 0.48, 0.69])
ax.set_facecolor('#0d0d1a')
ax.set_xlim(-14, 14)
ax.set_ylim(-14, 14)
ax.set_aspect('equal')
ax.grid(True, color='#ffffff12', linewidth=0.5)
ax.set_title("Laplacian (M,N)-pattern formation", color='white', fontsize=13)
ax.tick_params(colors='#aaa')
for sp in ax.spines.values():
    sp.set_edgecolor('#333')

# graph inset (interactive)
ax_g = fig.add_axes([0.58, 0.55, 0.38, 0.39])
ax_g.set_facecolor('#0d0d1a')
ax_g.set_xlim(-1.45, 1.45)
ax_g.set_ylim(-1.45, 1.45)
ax_g.set_aspect('equal')
ax_g.set_title("click edges to toggle", color='#888', fontsize=9)
ax_g.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
for sp in ax_g.spines.values():
    sp.set_edgecolor('#555')

# connectivity indicator inside graph axes
conn_dot = ax_g.plot([1.28], [1.28], 'o', ms=10, color='#4caf50', zorder=10)[0]

# phase inset
ax_op = fig.add_axes([0.58, 0.25, 0.16, 0.22])
ax_op.set_facecolor('#0d0d1a')
ax_op.set_xlim(-1.4, 1.4)
ax_op.set_ylim(-1.4, 1.4)
ax_op.set_aspect('equal')
ax_op.set_title("phases e^{iθ}", color='white', fontsize=9)
ax_op.tick_params(colors='#aaa', labelsize=6)
for sp in ax_op.spines.values():
    sp.set_edgecolor('#333')
ax_op.add_patch(MplCircle((0, 0), 1, fill=False, color='#444', lw=1))

# order parameter bar chart
ax_bar = fig.add_axes([0.78, 0.25, 0.18, 0.22])
ax_bar.set_facecolor('#0d0d1a')
ax_bar.set_title("|p_mθ|", color='white', fontsize=9)
ax_bar.tick_params(colors='#aaa', labelsize=7)
ax_bar.set_ylim(0, 1)
for sp in ax_bar.spines.values():
    sp.set_edgecolor('#333')

info_text = fig.text(0.77, 0.52, '', color='white', fontsize=8,
                     va='top', fontfamily='monospace')

# ── artists: graph inset ──────────────────────────────────────────────
EDGE_ON_ALPHA  = 0.55
EDGE_OFF_ALPHA = 0.06

graph_edge_lines = []
for idx, (k, j) in enumerate(edges):
    a = EDGE_ON_ALPHA if A[k, j] > 0 else EDGE_OFF_ALPHA
    ln, = ax_g.plot([gx[k], gx[j]], [gy[k], gy[j]], '-',
                    color='white', lw=1.8, alpha=a, zorder=1,
                    solid_capstyle='round')
    graph_edge_lines.append(ln)

graph_node_dots = []
for k in range(N):
    dot, = ax_g.plot([gx[k]], [gy[k]], 'o', color=colors[k % 10], ms=9,
                     zorder=5, markeredgecolor='white', markeredgewidth=0.5)
    graph_node_dots.append(dot)

# ── artists: main plot ────────────────────────────────────────────────
main_edge_lines = []
for idx, (k, j) in enumerate(edges):
    ln, = ax.plot([], [], '-', color='#ffffff30', linewidth=0.7, zorder=1)
    main_edge_lines.append(ln)

trail_lines    = [ax.plot([], [], '-', color=colors[k % 10], lw=0.8, alpha=0.45)[0] for k in range(N)]
dots           = [ax.plot([], [], 'o', color=colors[k % 10], ms=7, zorder=5)[0] for k in range(N)]
heading_arrows = []
for k in range(N):
    arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle='->', color=colors[k % 10], lw=1.5))
    heading_arrows.append(arr)

center_dots  = [ax.plot([], [], 'o', color=colors[k % 10], ms=4, alpha=0.3, zorder=3)[0] for k in range(N)]
center_lines = [ax.plot([], [], '--', color=colors[k % 10], lw=0.8, alpha=0.3, zorder=3)[0] for k in range(N)]

phase_dots = [ax_op.plot([], [], 'o', color=colors[k % 10], ms=5)[0] for k in range(N)]
op_arrow   = ax_op.annotate('', xy=(0, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='white', lw=2))
op_text    = ax_op.text(0, -1.35, '', color='white', fontsize=7,
                        ha='center', fontfamily='monospace')

bar_rects       = ax_bar.bar(range(1, M + 1), np.zeros(M),
                             color='#4fc3f7', edgecolor='#0d0d1a', width=0.6)
bar_target_lines = []

# ── graph interaction ─────────────────────────────────────────────────
def update_graph_display():
    for idx, (k, j) in enumerate(edges):
        a = EDGE_ON_ALPHA if A[k, j] > 0 else EDGE_OFF_ALPHA
        graph_edge_lines[idx].set_alpha(a)
    conn = graph_connected(A)
    conn_dot.set_color('#4caf50' if conn else '#f44336')

def on_click(event):
    global A, L
    if event.inaxes != ax_g or event.xdata is None:
        return
    px, py = event.xdata, event.ydata
    best_dist = float('inf')
    best_idx  = -1
    for idx, (k, j) in enumerate(edges):
        d = pt_seg_dist(px, py, gx[k], gy[k], gx[j], gy[j])
        if d < best_dist:
            best_dist = d
            best_idx  = idx
    if best_dist < 0.12 and best_idx >= 0:
        k, j = edges[best_idx]
        if A[k, j] > 0:
            A[k, j] = 0.0
            A[j, k] = 0.0
        else:
            A[k, j] = 1.0
            A[j, k] = 1.0
        L = build_laplacian(A)
        update_graph_display()

fig.canvas.mpl_connect('button_press_event', on_click)

# ── sliders & buttons ──────────────────────────────────────────────────
ax_M_s = plt.axes([0.08, 0.20, 0.46, 0.022], facecolor='#1a1a2e')
ax_Ks  = plt.axes([0.08, 0.17, 0.46, 0.022], facecolor='#1a1a2e')
ax_Km  = plt.axes([0.08, 0.14, 0.46, 0.022], facecolor='#1a1a2e')
ax_W   = plt.axes([0.08, 0.11, 0.46, 0.022], facecolor='#1a1a2e')
ax_N_s = plt.axes([0.08, 0.08, 0.46, 0.022], facecolor='#1a1a2e')

sl_M  = Slider(ax_M_s,'M (clusters)',    1, 12, valinit=M,  valstep=1, color='#f48fb1')
sl_Ks = Slider(ax_Ks, 'K_sp (spacing)', -4.0, 0.0, valinit=K_sp,  color='#4fc3f7')
sl_Km = Slider(ax_Km, 'K (phase gain)',  0.05, 4.0, valinit=K_mag, color='#ffb74d')
sl_W  = Slider(ax_W,  'ω₀ (rotation)',  -1.5, 1.5, valinit=omega0,color='#ce93d8')
sl_N  = Slider(ax_N_s,'N',               2,   24,  valinit=N, valstep=1, color='#81c784')

for sl in (sl_M, sl_Ks, sl_Km, sl_W, sl_N):
    sl.label.set_color('white')
    sl.valtext.set_color('white')

ax_btn  = plt.axes([0.08, 0.04, 0.07, 0.025], facecolor='#1a1a2e')
ax_ic   = plt.axes([0.17, 0.04, 0.10, 0.025], facecolor='#1a2a1a')
ax_ring = plt.axes([0.58, 0.51, 0.10, 0.03], facecolor='#1a2a1a')
ax_comp = plt.axes([0.70, 0.51, 0.12, 0.03], facecolor='#1a2a1a')
ax_clr  = plt.axes([0.84, 0.51, 0.10, 0.03], facecolor='#1a1a2e')

btn_reset = Button(ax_btn,  'Reset',    color='#1a1a2e', hovercolor='#2a2a3e')
btn_ideal = Button(ax_ic,   'Ideal IC', color='#1a2a1a', hovercolor='#2a3a2a')
btn_ring  = Button(ax_ring, 'Ring',     color='#1a2a1a', hovercolor='#2a3a2a')
btn_comp  = Button(ax_comp, 'Complete', color='#1a2a1a', hovercolor='#2a3a2a')
btn_clr   = Button(ax_clr,  'Clear',   color='#1a1a2e', hovercolor='#2a2a3e')
for b in (btn_reset, btn_ideal, btn_ring, btn_comp, btn_clr):
    b.label.set_color('white')

# ── rebuild everything when N changes ─────────────────────────────────
def full_rebuild():
    global edges, L
    global graph_edge_lines, graph_node_dots
    global main_edge_lines, trail_lines, dots, heading_arrows, phase_dots
    global center_dots, center_lines
    global colors, trail_xs, trail_ys
    global bar_rects, bar_target_lines

    edges = edge_pairs(N)
    globals()['gx'], globals()['gy'] = node_pos(N)

    L = build_laplacian(A)
    colors = cm.tab10(np.linspace(0, 1, max(N, 1)))
    trail_xs[:] = [[rk.real] for rk in r]
    trail_ys[:] = [[rk.imag] for rk in r]

    # clear graph inset
    for art in graph_edge_lines + graph_node_dots:
        art.remove()
    for txt in list(ax_g.texts):
        txt.remove()

    gx_l, gy_l = globals()['gx'], globals()['gy']
    graph_edge_lines[:] = []
    for idx, (k, j) in enumerate(edges):
        a = EDGE_ON_ALPHA if A[k, j] > 0 else EDGE_OFF_ALPHA
        ln, = ax_g.plot([gx_l[k], gx_l[j]], [gy_l[k], gy_l[j]], '-',
                        color='white', lw=1.8, alpha=a, zorder=1,
                        solid_capstyle='round')
        graph_edge_lines.append(ln)
    graph_node_dots[:] = []
    for k in range(N):
        dot, = ax_g.plot([gx_l[k]], [gy_l[k]], 'o', color=colors[k % 10], ms=9,
                         zorder=5, markeredgecolor='white', markeredgewidth=0.5)
        graph_node_dots.append(dot)

    # clear main plot per-particle artists
    for art in (main_edge_lines + trail_lines + dots + heading_arrows +
                phase_dots + center_dots + center_lines):
        art.remove()

    main_edge_lines[:] = []
    for idx, (k, j) in enumerate(edges):
        ln, = ax.plot([], [], '-', color='#ffffff30', linewidth=0.7, zorder=1)
        main_edge_lines.append(ln)

    trail_lines[:] = [ax.plot([], [], '-', color=colors[k % 10], lw=0.8, alpha=0.45)[0] for k in range(N)]
    dots[:] = [ax.plot([], [], 'o', color=colors[k % 10], ms=7, zorder=5)[0] for k in range(N)]
    heading_arrows[:] = []
    for k in range(N):
        arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', color=colors[k % 10], lw=1.5))
        heading_arrows.append(arr)
    center_dots[:] = [ax.plot([], [], 'o', color=colors[k % 10], ms=4, alpha=0.3, zorder=3)[0] for k in range(N)]
    center_lines[:] = [ax.plot([], [], '--', color=colors[k % 10], lw=0.8, alpha=0.3, zorder=3)[0] for k in range(N)]
    phase_dots[:] = [ax_op.plot([], [], 'o', color=colors[k % 10], ms=5)[0] for k in range(N)]
    update_graph_display()

    # rebuild bar chart
    for rect in bar_rects:
        rect.remove()
    for ln in bar_target_lines:
        ln.remove()
    bar_target_lines.clear()

    ax_bar.cla()
    ax_bar.set_facecolor('#0d0d1a')
    ax_bar.set_title("|p_mθ|", color='white', fontsize=9)
    ax_bar.tick_params(colors='#aaa', labelsize=7)
    ax_bar.set_ylim(0, 1)
    for sp in ax_bar.spines.values():
        sp.set_edgecolor('#333')
    ax_bar.set_xticks(range(1, M + 1))
    ax_bar.set_xticklabels([f"m={m}" for m in range(1, M + 1)], color='#aaa', fontsize=6)

    for m in range(1, M + 1):
        target = 1.0 / M if m == M else 0.0
        ln = ax_bar.axhline(target, color='#ff7043', lw=1, linestyle='--', alpha=0.7,
                            xmin=(m - 1) / M, xmax=m / M)
        bar_target_lines.append(ln)

    new_bars = ax_bar.bar(range(1, M + 1), np.zeros(M),
                          color='#4fc3f7', edgecolor='#0d0d1a', width=0.6)
    bar_rects[:] = list(new_bars)

# ── callbacks ─────────────────────────────────────────────────────────
def reset(event):
    global r, theta, N, M, K_sp, K_mag, omega0, A
    N      = int(sl_N.val)
    M      = max(1, min(int(sl_M.val), N))
    K_sp   = sl_Ks.val
    K_mag  = sl_Km.val
    omega0 = sl_W.val
    r, theta = init_particles(N)
    A = make_ring(N)
    full_rebuild()

def ideal_ic(event):
    global r, theta, trail_xs, trail_ys, N, M
    N = int(sl_N.val)
    M = max(1, min(int(sl_M.val), N))
    rho = 1.0 / abs(omega0) if abs(omega0) > 1e-3 else 3.0
    ideal_theta = np.array([2 * np.pi * (k % M) / M for k in range(N)])
    theta_new = ideal_theta + np.random.randn(N) * 0.15
    phi = np.linspace(0, 2 * np.pi, N, endpoint=False)
    r_new = rho * np.exp(1j * phi)
    r, theta = r_new, theta_new
    trail_xs[:] = [[rk.real] for rk in r]
    trail_ys[:] = [[rk.imag] for rk in r]
    full_rebuild()

def set_ring(event):
    global A, L
    A = make_ring(N)
    L = build_laplacian(A)
    update_graph_display()

def set_complete(event):
    global A, L
    A = make_complete(N)
    L = build_laplacian(A)
    update_graph_display()

def set_clear(event):
    global A, L
    A = np.zeros((N, N))
    L = build_laplacian(A)
    update_graph_display()

def on_M(val):   global M;     M     = max(1, min(int(sl_M.val), N)); full_rebuild()
def on_Ks(val):  global K_sp;  K_sp  = sl_Ks.val
def on_Km(val):  global K_mag; K_mag = sl_Km.val
def on_W(val):   global omega0; omega0 = sl_W.val
def on_N(val):   reset(None)

sl_M.on_changed(on_M)
sl_Ks.on_changed(on_Ks)
sl_Km.on_changed(on_Km)
sl_W.on_changed(on_W)
sl_N.on_changed(on_N)
btn_reset.on_clicked(reset)
btn_ideal.on_clicked(ideal_ic)
btn_ring.on_clicked(set_ring)
btn_comp.on_clicked(set_complete)
btn_clr.on_clicked(set_clear)

# ── animation ──────────────────────────────────────────────────────────
def update(frame):
    global r, theta, trail_xs, trail_ys

    d_max = max(A.sum(axis=1).max(), 1e-10)

    if abs(omega0) < 1e-4:
        u = np.zeros(N)
    else:
        u = compute_controls(r, theta, L, d_max, K_sp, M, K_mag, omega0)

    r     = r     + np.exp(1j * theta) * dt
    theta = theta + u * dt

    # circle centers
    if abs(omega0) > 1e-4:
        c = r + (1j / omega0) * np.exp(1j * theta)
    else:
        c = np.zeros(N, dtype=complex)

    # order parameters
    pms     = [order_param(theta, m) for m in range(1, M + 1)]
    pm_mags = [abs(p) for p in pms]
    p1_disp = np.mean(np.exp(1j * theta))

    # spacing potential
    s = compute_s(r, theta, omega0)
    Ls = L @ s
    QL = np.real(np.conj(s) @ Ls) / (2 * d_max) if d_max > 0.5 else 0.0

    # main plot edges
    for idx, (k, j) in enumerate(edges):
        if A[k, j] > 0:
            main_edge_lines[idx].set_data(
                [r[k].real, r[j].real], [r[k].imag, r[j].imag])
            main_edge_lines[idx].set_alpha(0.25)
        else:
            main_edge_lines[idx].set_data([], [])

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
        state = f"({M},{N})-PATTERN"
    elif abs(p1_disp) > 0.9:
        state = "SYNCHRONIZED"
    else:
        state = "transient..."

    Km = Km_vector(M, K_mag)
    km_str = " ".join([f"K{m}={Km[m-1]:+.1f}" for m in range(1, M + 1)])
    divides = "yes" if N % M == 0 else f"no (N/M={N/M:.1f})"
    rho_str = f"ρ₀={1/abs(omega0):.2f}" if abs(omega0) > 1e-3 else "ω₀=0"
    n_edges = int(A.sum() / 2)

    info_text.set_text(
        f"N={N} M={M} edges={n_edges}\n"
        f"M|N: {divides}\n"
        f"K_sp={K_sp:+.1f} {rho_str}\n"
        f"{km_str}\n"
        f"Q_L={QL:.3f}\n\n"
        f"{state}"
    )

    return (main_edge_lines + trail_lines + dots + center_dots + center_lines +
            [op_arrow, op_text, info_text] + phase_dots + list(bar_rects))

ani = animation.FuncAnimation(
    fig, update, interval=int(dt * 1000),
    blit=False, cache_frame_data=False
)

plt.show()
