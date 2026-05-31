"""
Step 5: Laplacian phase control with interactive graph editor

  Click edges in the graph panel to toggle connections on/off.
  Presets: Ring (2-circulant), Complete (all-to-all), Clear.

  Graph-adapted phase potential (eq. 7):
    W_m(θ) = (1/(2m² d_max)) <e^{imθ}, L e^{imθ}>

  Gradient control (eq. 8):
    u_k = ω₀ + (K/(m·d_max)) Σ_{j∼k} sin(m(θ_k − θ_j))

  K < 0  →  synchronization modulo 2π/m
  K > 0  →  balancing modulo 2π/m
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
import matplotlib.cm as cm
from matplotlib.patches import Circle as MplCircle

# ── parameters ─────────────────────────────────────────────────────────
N      = 8
dt     = 0.05
TRAIL  = 200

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

# ── control law ────────────────────────────────────────────────────────
def compute_controls(theta, L, d_max, K, omega0, m):
    if d_max < 1e-10:
        return np.full(len(theta), omega0)
    eimth = np.exp(1j * m * theta)
    Lv = L @ eimth
    return omega0 + (K / (m * d_max)) * np.real(np.conj(Lv) * 1j * eimth)

# ── initial state ──────────────────────────────────────────────────────
def init_particles(N, spread=5.0):
    r     = (np.random.rand(N) - 0.5) * spread + 1j * (np.random.rand(N) - 0.5) * spread
    theta = np.random.uniform(0, 2 * np.pi, N)
    return r, theta

np.random.seed(42)
r, theta = init_particles(N)
K      = -0.5
omega0 = 0.0
m_harm = 1

A     = make_ring(N)
L     = build_laplacian(A)
edges = edge_pairs(N)
gx, gy = node_pos(N)

colors   = cm.tab10(np.linspace(0, 1, N))
trail_xs = [[rk.real] for rk in r]
trail_ys = [[rk.imag] for rk in r]

# ── figure ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(10, 8))
fig.patch.set_facecolor('#0d0d1a')
plt.subplots_adjust(bottom=0.17)

ax = fig.add_axes([0.05, 0.17, 0.48, 0.77])
ax.set_facecolor('#0d0d1a')
ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)
ax.set_aspect('equal')
ax.grid(True, color='#ffffff15', linewidth=0.5)
ax.set_title("Laplacian phase control", color='white', fontsize=13)
ax.tick_params(colors='#aaa')
for sp in ax.spines.values():
    sp.set_edgecolor('#333')

# graph inset (interactive)
ax_g = fig.add_axes([0.58, 0.48, 0.38, 0.46])
ax_g.set_facecolor('#0d0d1a')
ax_g.set_xlim(-1.45, 1.45)
ax_g.set_ylim(-1.45, 1.45)
ax_g.set_aspect('equal')
ax_g.set_title("click edges to toggle", color='#888', fontsize=9)
ax_g.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
for sp in ax_g.spines.values():
    sp.set_edgecolor('#555')

# connectivity indicator inside graph axes
conn_dot  = ax_g.plot([1.28], [1.28], 'o', ms=10, color='#4caf50', zorder=10)[0]

# phase inset
ax_op = fig.add_axes([0.58, 0.17, 0.16, 0.22])
ax_op.set_facecolor('#0d0d1a')
ax_op.set_xlim(-1.4, 1.4)
ax_op.set_ylim(-1.4, 1.4)
ax_op.set_aspect('equal')
ax_op.set_title("|pθ|", color='white', fontsize=9)
ax_op.tick_params(colors='#aaa', labelsize=6)
for sp in ax_op.spines.values():
    sp.set_edgecolor('#333')
ax_op.add_patch(MplCircle((0, 0), 1, fill=False, color='#444', lw=1))

# info text
info_text = fig.text(0.77, 0.38, '', color='white', fontsize=9,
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

trail_lines = [ax.plot([], [], '-', color=colors[k % 10], linewidth=0.8, alpha=0.5)[0]
               for k in range(N)]
dots = [ax.plot([], [], 'o', color=colors[k % 10], markersize=7, zorder=5)[0]
        for k in range(N)]
heading_arrows = []
for k in range(N):
    arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
        arrowprops=dict(arrowstyle='->', color=colors[k % 10], lw=1.5))
    heading_arrows.append(arr)

# phase inset artists
op_arrow = ax_op.annotate('', xy=(0, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='white', lw=2))
phase_dots = [ax_op.plot([], [], 'o', color=colors[k % 10], markersize=5)[0]
              for k in range(N)]
op_text = ax_op.text(0, -1.3, '', color='white', fontsize=7,
                     ha='center', va='top', fontfamily='monospace')

# ── graph interaction ─────────────────────────────────────────────────
def update_graph_display():
    """Sync graph edge visuals with adjacency matrix A."""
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
ax_K   = plt.axes([0.08, 0.12, 0.46, 0.025], facecolor='#1a1a2e')
ax_W   = plt.axes([0.08, 0.08, 0.46, 0.025], facecolor='#1a1a2e')
ax_m   = plt.axes([0.08, 0.04, 0.46, 0.025], facecolor='#1a1a2e')
ax_N_s = plt.axes([0.08, 0.005, 0.20, 0.025], facecolor='#1a1a2e')

sl_K = Slider(ax_K, 'K (gain)',      -2.0, 2.0, valinit=K,      color='#4fc3f7')
sl_W = Slider(ax_W, 'ω₀ (bias)',    -1.5, 1.5, valinit=omega0, color='#ce93d8')
sl_m = Slider(ax_m, 'm (harmonic)',   1,   6,   valinit=m_harm, valstep=1, color='#f48fb1')
sl_N = Slider(ax_N_s,'N',             2,   16,  valinit=N,      valstep=1, color='#81c784')
for sl in (sl_K, sl_W, sl_m, sl_N):
    sl.label.set_color('white')
    sl.valtext.set_color('white')

ax_btn   = plt.axes([0.30, 0.005, 0.07, 0.025], facecolor='#1a1a2e')
ax_ring  = plt.axes([0.58, 0.44, 0.10, 0.03], facecolor='#1a2a1a')
ax_comp  = plt.axes([0.70, 0.44, 0.12, 0.03], facecolor='#1a2a1a')
ax_clr   = plt.axes([0.84, 0.44, 0.10, 0.03], facecolor='#1a1a2e')

btn_reset = Button(ax_btn,  'Reset',    color='#1a1a2e', hovercolor='#2a2a3e')
btn_ring  = Button(ax_ring, 'Ring',     color='#1a2a1a', hovercolor='#2a3a2a')
btn_comp  = Button(ax_comp, 'Complete', color='#1a2a1a', hovercolor='#2a3a2a')
btn_clr   = Button(ax_clr,  'Clear',   color='#1a1a2e', hovercolor='#2a2a3e')
for b in (btn_reset, btn_ring, btn_comp, btn_clr):
    b.label.set_color('white')

# ── rebuild everything when N changes ─────────────────────────────────
def full_rebuild():
    global edges, gx, gy, L
    global graph_edge_lines, graph_node_dots
    global main_edge_lines, trail_lines, dots, heading_arrows, phase_dots
    global colors, trail_xs, trail_ys

    edges = edge_pairs(N)
    gx_new, gy_new = node_pos(N)
    # ugly but needed: update module-level refs
    gx_arr = gx_new
    gy_arr = gy_new
    # can't reassign gx/gy directly in nested scope, use slice trick via arrays
    # instead, just use globals properly
    globals()['gx'] = gx_new
    globals()['gy'] = gy_new

    L = build_laplacian(A)
    colors = cm.tab10(np.linspace(0, 1, max(N, 1)))
    trail_xs[:] = [[rk.real] for rk in r]
    trail_ys[:] = [[rk.imag] for rk in r]

    # clear graph inset
    for art in graph_edge_lines + graph_node_dots:
        art.remove()
    # also remove old text labels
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
    for art in main_edge_lines + trail_lines + dots + heading_arrows + phase_dots:
        art.remove()

    main_edge_lines[:] = []
    for idx, (k, j) in enumerate(edges):
        ln, = ax.plot([], [], '-', color='#ffffff30', linewidth=0.7, zorder=1)
        main_edge_lines.append(ln)

    trail_lines[:] = [ax.plot([], [], '-', color=colors[k % 10], linewidth=0.8, alpha=0.5)[0]
                      for k in range(N)]
    dots[:] = [ax.plot([], [], 'o', color=colors[k % 10], markersize=7, zorder=5)[0]
               for k in range(N)]
    heading_arrows[:] = []
    for k in range(N):
        arr = ax.annotate('', xy=(0, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle='->', color=colors[k % 10], lw=1.5))
        heading_arrows.append(arr)
    phase_dots[:] = [ax_op.plot([], [], 'o', color=colors[k % 10], markersize=5)[0]
                     for k in range(N)]
    update_graph_display()

# ── callbacks ─────────────────────────────────────────────────────────
def reset(event):
    global r, theta, N, K, omega0, m_harm, A
    N      = int(sl_N.val)
    K      = sl_K.val
    omega0 = sl_W.val
    m_harm = int(sl_m.val)
    r, theta = init_particles(N)
    A = make_ring(N)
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

def on_K(val):   global K;      K      = sl_K.val
def on_W(val):   global omega0; omega0 = sl_W.val
def on_m(val):   global m_harm; m_harm = int(sl_m.val)
def on_N(val):   reset(None)

sl_K.on_changed(on_K)
sl_W.on_changed(on_W)
sl_m.on_changed(on_m)
sl_N.on_changed(on_N)
btn_reset.on_clicked(reset)
btn_ring.on_clicked(set_ring)
btn_comp.on_clicked(set_complete)
btn_clr.on_clicked(set_clear)

# ── animation ──────────────────────────────────────────────────────────
def update(frame):
    global r, theta, trail_xs, trail_ys

    d_max = max(A.sum(axis=1).max(), 1e-10)
    u = compute_controls(theta, L, d_max, K, omega0, m_harm)

    r     = r     + np.exp(1j * theta) * dt
    theta = theta + u * dt

    p_theta = np.mean(np.exp(1j * theta))
    p_mag   = abs(p_theta)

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

    op_arrow.xy     = (p_theta.real, p_theta.imag)
    op_arrow.xytext = (0, 0)
    op_text.set_text(f"|pθ| = {p_mag:.3f}")

    # compute W_m for display
    eimth = np.exp(1j * m_harm * theta)
    Wm = np.real(np.conj(eimth) @ L @ eimth) / (2 * m_harm**2 * d_max) if d_max > 0.5 else 0.0

    n_edges = int(A.sum() / 2)
    state = "SYNCHRONIZED" if p_mag > 0.95 else "BALANCED" if p_mag < 0.05 else "transient"
    rho_str = f"ρ₀ = {1/abs(omega0):.2f}" if abs(omega0) > 1e-3 else "ρ₀ = ∞"

    info_text.set_text(
        f"N={N}  edges={n_edges}\n"
        f"m={m_harm}  K={K:+.2f}\n"
        f"ω₀={omega0:+.2f}  {rho_str}\n\n"
        f"|pθ| = {p_mag:.3f}\n"
        f"W_m  = {Wm:.4f}\n\n"
        f"{state}"
    )

    return (main_edge_lines + trail_lines + dots +
            [op_arrow, op_text, info_text] + phase_dots)

ani = animation.FuncAnimation(
    fig, update, interval=int(dt * 1000),
    blit=False, cache_frame_data=False
)

plt.show()
