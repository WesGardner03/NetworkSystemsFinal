# Multi-Agent Formation Control — Interactive Simulations

Interactive Python simulations of multi-agent particle systems following the framework of Sepulchre, Paley & Leonard (2007). Each script is a standalone animation with real-time sliders and buttons — no setup beyond installing dependencies.

The particles obey unit-speed dynamics on the plane:

```
ṙₖ = e^(iθₖ)     (position evolves in heading direction)
θ̇ₖ = uₖ          (heading turns at control rate)
```

The simulations walk through increasingly general control laws — from a single particle up to (M,N)-pattern formations over arbitrary communication graphs.

---

## Quickstart

### Option A — uv (recommended)

[uv](https://docs.astral.sh/uv/) manages the environment and dependencies in one step.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and run any simulation
git clone <repo-url>
cd network-systems/code
uv run step1_single_particle.py
```

`uv run` automatically creates a virtual environment and installs dependencies on the first run. No manual `pip install` needed.

### Option B — pip + venv

```bash
git clone <repo-url>
cd network-systems/code

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install numpy matplotlib
python step1_single_particle.py
```

### Requirements

- Python 3.11+
- numpy, matplotlib (installed automatically by either method above)

---

## Simulations

Run each script with `uv run <script>` or `python <script>`.

### `step1_single_particle.py` — Single Particle
The simplest case: one particle controlled by a constant turning rate `u`.
- **u = 0** → straight-line motion
- **u ≠ 0** → circular orbit of radius `1/|u|`

Use the slider to change `u` in real time and watch the trajectory change.

---

### `step2_alltoall_phase.py` — All-to-All Phase Coupling
N particles coupled through their headings via the gradient of a phase potential (eq. 5):

```
uₖ = ω₀ − (K/N) Σⱼ sin(θₖ − θⱼ)
```

**Controls:** K gain slider, ω₀ bias slider, N particle count slider, Reset, Saddle Point IC, Perturbation toggle.

| Setting | Behavior |
|---|---|
| K < 0 | Headings synchronize (parallel formation) |
| K > 0 | Headings balance to splay state |
| ω₀ ≠ 0 | Particles orbit circles of radius `1/|ω₀|` |

The inset panel shows the order parameter `|pθ|` on the unit circle. The **Saddle Point IC** button places the system exactly at an unstable equilibrium — toggle **Perturbation ON** to watch it escape.

---

### `step3_circular.py` — Circular Formation (All-to-All)
Combines a spacing potential with phase control to drive particles onto a common circle. Implements eq. (17) (spacing only) and eq. (19) (spacing + phase arrangement).

**Controls:** κ spacing gain, K phase gain, ω₀ bias, mode toggle (eq. 17 / eq. 19), Reset.

| K | Phase behavior on the circle |
|---|---|
| K < 0 | Headings synchronize (particles clump) |
| K > 0 | Headings balance (particles spread evenly) |

---

### `step4_lyapunov.py` — Lyapunov Landscape
Visualizes the Lyapunov function `V(r,θ) = κS(r,θ) + U(θ)` as a 2D heatmap over heading space, alongside the live particle simulation. Shows how the potential landscape changes as you adjust gains. Useful for building intuition about where stable/unstable equilibria are.

---

### `step4_mn_pattern.py` — (M,N)-Pattern Formation (All-to-All)
Drives particles into (M,N)-patterns — M evenly-spaced clusters — using a superposition of Fourier phase potentials (eq. 37):

```
U^{M,N} = Σₘ Kₘ Uₘ,    Uₘ = (N/2)|p_mθ|²
```

Sliders for each Kₘ gain let you tune the pattern in real time.

---

### `step5_laplacian_phase.py` — Laplacian Phase Control
Extends phase coupling to arbitrary communication graphs. The graph-adapted phase potential (eq. 7) replaces the all-to-all sum with a Laplacian inner product:

```
uₖ = ω₀ + (K / m·d_max) Σⱼ~ₖ sin(m(θₖ − θⱼ))
```

**Interactive graph editor:** click any edge in the graph panel to toggle it on or off. Preset buttons set Ring or Complete topologies. Observe how connectivity affects synchronization vs. balancing.

---

### `step6_laplacian_circular.py` — Laplacian Circular Formation
Combines Laplacian spacing control (Theorem 5) with phase control over a user-editable graph. The spacing variable `sₖ = e^(iθₖ) − iω₀rₖ` drives circle centers to consensus.

**Modes:** Spacing only, or Spacing + Phase. Edit the graph live to explore how limited communication changes formation quality.

---

### `step7_laplacian_mn.py` — Laplacian (M,N)-Pattern
The most general simulation: (M,N)-pattern formation over an arbitrary communication graph, using the combined Lyapunov function (eq. 24) and control law (eq. 27):

```
uₖ = ω₀ + (K/d_max)⟨Lₖs, ie^{iθₖ}⟩ + Σₘ Kₘ ∂Wₘ/∂θₖ
```

Gain rule for stability (Theorem 7): `K₁,...,K_{M-1} > 0` and `K_M < −Σₘ Kₘ`.

Interactive graph editor included. Sliders for each Fourier mode gain.

---

## Reference

R. Sepulchre, D. Paley & N. Leonard, "Stabilization of Planar Collective Motion with Limited Communication," *IEEE Transactions on Automatic Control*, 2008.
