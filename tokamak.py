#!/usr/bin/env python3
"""
TOKAMAK · Fusion Reactor Simulator  — with Chamber Interior View
D-T Bosch-Hale 1992 reactivity model · numpy pixel renderer

Requires: numpy, matplotlib
  pip install numpy matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Slider
from matplotlib.animation import FuncAnimation
import warnings
warnings.filterwarnings('ignore')

# ── PALETTE ────────────────────────────────────────────────────────────────────
BG    = '#04060c'
BG2   = '#080d16'
CYAN  = '#00e5ff'
AMBER = '#ffab00'
GREEN = '#00e676'
RED   = '#ff4444'
WHITE = '#c4d4e4'
DIM   = '#3a4a5a'
DIM2  = '#566878'

# ── PHYSICS ────────────────────────────────────────────────────────────────────
E_DT = 2.818e-12   # J  (17.59 MeV per D-T event)
V_P  = 840.0       # m3 (plasma volume, ITER-class)

def sigmav(T_keV):
    """Bosch-Hale 1992 D-T thermonuclear reactivity [m3/s]"""
    if T_keV <= 0.2:
        return 0.0
    BG_, mrc2 = 34.3827, 1124656.0
    C = [1.17302e-9, 1.51361e-2, 7.51886e-2,
         4.60643e-3,  1.35e-2,  -1.0675e-4, 1.366e-5]
    T = float(T_keV)
    th = T / (1 - T*(C[1]+T*(C[3]+T*C[5])) / (1+T*(C[2]+T*(C[4]+T*C[6]))))
    xi = (BG_**2 / (4*th)) ** (1/3)
    sv = C[0] * th * np.sqrt(xi / (mrc2 * T**3)) * np.exp(-3 * xi)
    return max(0.0, float(sv) * 1e-6)

def calc_physics(T_keV, n19, tau):
    n      = n19 * 1e19
    sv     = sigmav(T_keV)
    T_J    = T_keV * 1.602e-16
    Pfus   = (n * n / 4) * sv * E_DT * V_P
    W      = 3 * n * T_J * V_P
    Ploss  = W / tau
    Palpha = 0.2 * Pfus
    Pext   = max(0.0, Ploss - Palpha)
    Q      = Pfus / Pext if Pext > 500 else (999.0 if Pfus > 1e4 else 0.0)
    return dict(Pfus=Pfus, W=W, Ploss=Ploss, Palpha=Palpha,
                Pext=Pext, Q=Q, nTau=n * tau, sv=sv)

def lawson_nt(Q_target, T_keV):
    sv = sigmav(T_keV)
    if sv <= 0:
        return np.nan
    return 12 * T_keV * 1.602e-16 / (sv * E_DT * (1 / Q_target + 0.2))

# ── MUTABLE STATE ──────────────────────────────────────────────────────────────
state    = dict(T=20.0, n=2.0, tau=5.0)
ph       = calc_physics(state['T'], state['n'], state['tau'])
q_hist   = [None] * 100
frame_n  = [0]
elm_life = [0]

# ══════════════════════════════════════════════════════════════════════════════
# CHAMBER INTERIOR — PRE-COMPUTED GEOMETRY
#
# Pixel-based render of the D-T plasma cross-section as seen from inside
# the vacuum vessel. Colors based on emission physics:
#
#   Core  (>15 keV, ~150M K) : bremsstrahlung dominated -> blue-white
#   Mid   ( 5-15 keV)        : electron continuum + H lines -> blue
#   Edge  ( 0.5-5 keV)       : impurity/H line emission -> blue-violet
#   SOL   (<200 eV)          : Halpha (656 nm) dominated -> pink
#   Divertor strike points   : recycling + surface heat -> orange-white
#
# Geometry: asymmetric ellipse approximating the D-shape
#   kappa = 1.75 (elongation), delta = 0.35 (triangularity)
# ══════════════════════════════════════════════════════════════════════════════

CHAM_W, CHAM_H = 620, 210

def _init_chamber_geometry():
    Y_g, X_g = np.mgrid[0:CHAM_H, 0:CHAM_W]

    cx = CHAM_W * 0.500
    cy = CHAM_H * 0.498

    # Plasma minor radii in pixels (asymmetric for D-shape)
    a_out = CHAM_H * 0.292   # outboard
    a_in  = CHAM_H * 0.212   # inboard (compressed flat side)
    a_y   = CHAM_H * 0.368   # vertical (kappa=1.75 baked in)

    dx = X_g.astype(float) - cx
    dy = Y_g.astype(float) - cy

    a_x = np.where(dx >= 0, a_out, a_in)
    rho = np.sqrt((dx / a_x)**2 + (dy / a_y)**2)

    # Outer oval — vacuum vessel cross-section boundary
    vx   = (X_g / CHAM_W - 0.5) * 2.0
    vy   = (Y_g / CHAM_H - 0.5) * 2.0
    oval = np.sqrt((vx / 0.95)**2 + (vy / 0.90)**2)
    outside = oval > 1.0

    # Tungsten/beryllium first-wall tiles (regular rectangular pattern)
    tx = (X_g // 24).astype(int)
    ty = (Y_g // 17).astype(int)
    tv = 0.060 + ((tx + ty) % 2) * 0.022
    tube_dim = np.clip(1.0 - oval * 0.58, 0.10, 1.0)   # vignette toward edges

    tile_bg = np.stack([
        tv * 0.68 * tube_dim,
        tv * 0.79 * tube_dim,
        tv * 0.96 * tube_dim,
    ], axis=-1)
    tile_bg[outside] = [0.018, 0.022, 0.032]

    # Wall ring (thin boundary at LCFS / first-wall transition)
    wall_ring = (oval > 0.87) & (oval < 0.99)

    # SOL band (scrape-off layer, just outside LCFS)
    sol_band  = (rho >= 1.00) & (rho < 1.22) & (~outside)
    rho_sol_f = np.clip((rho - 1.0) / 0.22, 0, 1)

    # Divertor target region (bottom of D, below X-point)
    div_band = (dy > a_y * 0.80) & (rho < 1.35) & (~outside)
    dy_div   = np.clip((dy - a_y * 0.80) / (a_y * 0.45), 0, 1)

    # Turbulence spatial modes (fixed seeds, animated by frame phase)
    np.random.seed(42)
    xn = (X_g / CHAM_W) * 2 * np.pi
    yn = (Y_g / CHAM_H) * 2 * np.pi
    modes = []
    for _ in range(6):
        fx = np.random.uniform(3, 10)
        fy = np.random.uniform(2, 7)
        px = np.random.uniform(0, 2 * np.pi)
        py = np.random.uniform(0, 2 * np.pi)
        pt = np.random.uniform(0, 2 * np.pi)
        modes.append((np.sin(fx * xn + px), np.sin(fy * yn + py), pt))

    return dict(
        rho=rho, dx=dx, dy=dy,
        a_y=a_y, a_out=a_out, a_in=a_in,
        tile_bg=tile_bg, outside=outside,
        wall_ring=wall_ring,
        sol_band=sol_band, rho_sol_f=rho_sol_f,
        div_band=div_band, dy_div=dy_div,
        modes=modes,
    )

_CG = _init_chamber_geometry()


def render_chamber(T_keV, Q, frame):
    rho = _CG['rho']
    img = _CG['tile_bg'].copy()

    # ── Turbulence (animated sum-of-sines perturbation) ────────────────────────
    t    = frame * 0.040
    turb = np.zeros((CHAM_H, CHAM_W))
    for s0, s1, pt in _CG['modes']:
        turb += s0 * np.cos(t + pt) + s1 * np.sin(t * 0.68 + pt + 1.27)
    turb /= len(_CG['modes']) * 2.0

    # Perturbation peaks at LCFS
    edge_weight = np.clip(rho * (2.0 - rho), 0, 1)
    rho_eff = np.clip(rho + 0.048 * turb * edge_weight, 0.0, None)

    # ── Radial temperature profile T(rho) ─────────────────────────────────────
    # Peaked profile: T(rho) = T0 * (1 - rho^2)^alpha
    T_prof = T_keV * np.maximum(0.0, 1.0 - rho_eff**2) ** 1.90

    in_plasma = rho < 1.0

    # ── Emission brightness ────────────────────────────────────────────────────
    # Bremsstrahlung ~ n^2 * sqrt(T); encoded as radial profile * Q enhancement
    qf   = min(Q / 10.0, 1.0)
    peak = 0.46 + qf * 0.44
    bri  = peak * np.where(in_plasma, np.maximum(0, 1 - rho**2) ** 0.62, 0.0)

    # Normalized temperature fraction (0 = cold, 1 = core temperature)
    t_n = np.clip(T_prof / max(T_keV, 1.0), 0.0, 1.0)

    # ── Spectral color model ───────────────────────────────────────────────────
    #
    # Hot core (t_n=1)  : R=0.82  G=0.93  B=1.00  (white-blue, bremsstrahlung)
    # Mid radius (0.5)  : R=0.30  G=0.60  B=1.00  (blue)
    # Pedestal (0.15)   : R=0.58  G=0.28  B=0.96  (blue-violet, impurity lines)
    # Edge/SOL (t_n=0)  : R=1.00  G=0.35  B=0.45  (pink, Halpha 656 nm)
    #
    R_p = bri * (0.20 + 0.64 * t_n**0.72
                 + 0.55 * np.maximum(0.0, 0.10 - t_n)**2.8)
    G_p = bri * (0.24 + 0.70 * t_n**1.10)
    B_p = bri * (0.70 + 0.30 * t_n**0.48)

    img[:, :, 0] = np.where(in_plasma, R_p, img[:, :, 0])
    img[:, :, 1] = np.where(in_plasma, G_p, img[:, :, 1])
    img[:, :, 2] = np.where(in_plasma, B_p, img[:, :, 2])

    # ── SOL — Halpha pink glow (scrape-off layer) ──────────────────────────────
    sol_f = np.where(_CG['sol_band'],
                     0.14 * np.maximum(0.0, 1.0 - _CG['rho_sol_f']),
                     0.0)
    img[:, :, 0] += sol_f * 1.00
    img[:, :, 1] += sol_f * 0.30
    img[:, :, 2] += sol_f * 0.38

    # ── Divertor strike zone — orange-white recycling plasma ───────────────────
    div_f = np.where(_CG['div_band'],
                     (0.16 + qf * 0.30) * np.maximum(0.0, 1.0 - _CG['dy_div']),
                     0.0)
    img[:, :, 0] += div_f * 1.00
    img[:, :, 1] += div_f * 0.55
    img[:, :, 2] += div_f * 0.20

    # ── First-wall / LCFS boundary ring ───────────────────────────────────────
    img[:, :, 0] = np.where(_CG['wall_ring'], img[:, :, 0] * 0.42 + 0.10, img[:, :, 0])
    img[:, :, 1] = np.where(_CG['wall_ring'], img[:, :, 1] * 0.42 + 0.14, img[:, :, 1])
    img[:, :, 2] = np.where(_CG['wall_ring'], img[:, :, 2] * 0.42 + 0.22, img[:, :, 2])

    # ── ELM flash — edge-localized mode instability ────────────────────────────
    if elm_life[0] > 0:
        ef = elm_life[0] / 22.0
        elm_zone = (rho > 0.83) & (rho < 1.16) & (~_CG['outside'])
        img[:, :, 0] = np.where(elm_zone, img[:, :, 0] + ef * 0.35, img[:, :, 0])
        img[:, :, 1] = np.where(elm_zone, img[:, :, 1] + ef * 0.17, img[:, :, 1])
        img[:, :, 2] = np.where(elm_zone, img[:, :, 2] + ef * 0.07, img[:, :, 2])

    return img.clip(0, 1)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

plt.style.use('dark_background')
fig = plt.figure(figsize=(16.0, 14.8), facecolor=BG)
fig.patch.set_facecolor(BG)

gs = GridSpec(4, 2, figure=fig,
              height_ratios=[4.2, 2.90, 3.8, 0.45],
              hspace=0.42, wspace=0.30,
              left=0.04, right=0.97, top=0.944, bottom=0.038)

ax_tok   = fig.add_subplot(gs[0, 0])
ax_gauge = fig.add_subplot(gs[0, 1])
ax_cham  = fig.add_subplot(gs[1, :])   # chamber interior — full width
ax_law   = fig.add_subplot(gs[2, 0])
ax_hist  = fig.add_subplot(gs[2, 1])

fig.suptitle('TOKAMAK  ·  FUSION REACTOR SIMULATOR',
             x=0.5, y=0.980, ha='center', va='top',
             fontsize=11, color=CYAN, fontfamily='monospace', fontweight='bold')


def style_ax(ax, title=''):
    ax.set_facecolor(BG2)
    for sp in ax.spines.values():
        sp.set_color(CYAN + '28')
    ax.tick_params(colors=DIM2, labelsize=7)
    if title:
        ax.set_title(title, color=DIM2, fontsize=7,
                     fontfamily='monospace', loc='left', pad=3)


for ax in [ax_tok, ax_gauge, ax_law, ax_hist]:
    style_ax(ax)


# ══════════════════════════════════════════════════════════════════════════════
# PANEL 1 — Poloidal Cross-Section
# ══════════════════════════════════════════════════════════════════════════════
ax_tok.set_aspect('equal')
ax_tok.axis('off')
ax_tok.set_title('Plasma Chamber  ·  Poloidal Cross-Section',
                 color=DIM2, fontsize=7, fontfamily='monospace', loc='left', pad=3)

KAP, DLTA = 1.75, 0.35
A_MAX = 2.0
TH = np.linspace(0, 2 * np.pi, 150)

def d_shape(a, kappa=KAP, delta=DLTA):
    x = a * np.cos(TH + delta * np.sin(TH))
    y = a * kappa * np.sin(TH)
    return np.append(x, x[0]), np.append(y, y[0])

aW = A_MAX * 1.18
xW, yW = d_shape(aW, KAP + 0.05, DLTA * 0.8)
ax_tok.plot(xW, yW, '-', color=CYAN, lw=0.9, alpha=0.16, zorder=2)

N_S = 18
flux_lines = []
for s in range(N_S, 0, -1):
    frac = s / N_S
    xf, yf = d_shape(A_MAX * frac)
    lw = 1.7 if s == 1 else 0.55
    ln, = ax_tok.plot(xf, yf, '-', lw=lw, color=CYAN, alpha=0.07, zorder=3)
    flux_lines.append((ln, frac))

elm_line, = ax_tok.plot([], [], '-', color=AMBER, lw=1, alpha=0.0, zorder=4)

xpt_y = -A_MAX * KAP * 1.04
ax_tok.scatter([0], [xpt_y], s=32, c=AMBER, marker='x', linewidths=1.5, zorder=6)
ax_tok.plot([-0.40, -0.10], [xpt_y + 0.11, xpt_y], '-', color=CYAN, lw=2.2, alpha=0.35, zorder=5)
ax_tok.plot([ 0.10,  0.40], [xpt_y, xpt_y + 0.11], '-', color=CYAN, lw=2.2, alpha=0.35, zorder=5)
ax_tok.scatter([0], [0], s=24, c=CYAN, marker='o', zorder=7, alpha=0.72)

ax_tok.text(0, xpt_y - 0.14, 'X-point',
            color=AMBER, fontsize=6.5, fontfamily='monospace',
            ha='center', va='top', zorder=8)
ax_tok.text(0.07, 0.08, 'mag. axis',
            color=CYAN, fontsize=6, fontfamily='monospace',
            ha='left', va='bottom', zorder=8, alpha=0.55)

xlim = aW * 1.15
ax_tok.set_xlim(-xlim - 0.3, xlim + 0.3)
ax_tok.set_ylim(-aW * (KAP + 0.06) * 1.14 - 0.2,
                 aW * (KAP + 0.06) * 1.14)

# Toroidal inset
ax_toro = ax_tok.inset_axes([0.66, 0.58, 0.33, 0.38])
ax_toro.set_facecolor(BG)
ax_toro.set_aspect('equal')
ax_toro.axis('off')
ax_toro.set_title('top-down  ·  toroidal',
                  color=DIM, fontsize=5, fontfamily='monospace',
                  loc='center', pad=2)
th_c = np.linspace(0, 2 * np.pi, 200)
R_t, r_t = 0.60, 0.22
for i in range(12):
    a_c = i / 12 * 2 * np.pi
    r1, r2 = R_t + r_t * 0.8, R_t + r_t * 1.25
    ax_toro.plot([r1 * np.cos(a_c), r2 * np.cos(a_c)],
                 [r1 * np.sin(a_c), r2 * np.sin(a_c)],
                 '-', color=CYAN, lw=1.3, alpha=0.28)
for ri in np.linspace(R_t - r_t * 0.88, R_t + r_t * 0.88, 7):
    al = max(0, 0.55 * (1 - abs(ri - R_t) / r_t))
    ax_toro.plot(ri * np.cos(th_c), ri * np.sin(th_c),
                 '-', color='#62d0f8', lw=0.65, alpha=al)
ax_toro.plot(R_t * np.cos(th_c), R_t * np.sin(th_c),
             '-', color=CYAN, lw=1.7, alpha=0.42)
ax_toro.set_xlim(-1.08, 1.08)
ax_toro.set_ylim(-1.08, 1.08)
quiv = [None]


# ══════════════════════════════════════════════════════════════════════════════
# PANEL 2 — Q Gauge
# ══════════════════════════════════════════════════════════════════════════════
ax_gauge.axis('off')
ax_gauge.set_title('Q Factor Gauge  ·  Plasma State',
                   color=DIM2, fontsize=7, fontfamily='monospace', loc='left', pad=3)

GX, GY = 0.30, 0.06
GR, GW = 0.30, 0.065

def q_to_deg(q):
    f = np.log1p(min(float(q), 20)) / np.log1p(20)
    return 180.0 * (1.0 - f)

ax_gauge.set_xlim(-0.04, 1.06)
ax_gauge.set_ylim(-0.08, 0.50)

ax_gauge.add_patch(
    mpatches.Wedge((GX, GY), GR, 0, 180, width=GW, color=WHITE, alpha=0.06, zorder=1))

for q0, q1, col in [(0, 1, RED), (1, 5, AMBER), (5, 10, GREEN), (10, 20, CYAN)]:
    t_lo = q_to_deg(q1)
    t_hi = q_to_deg(q0)
    ax_gauge.add_patch(
        mpatches.Wedge((GX, GY), GR, t_lo, t_hi, width=GW,
                       color=col, alpha=0.38, zorder=2))

for qT, lbl in [(0, '0'), (1, '1'), (5, '5'), (10, '10'), (20, 'inf')]:
    deg = q_to_deg(qT)
    rad = np.radians(deg)
    ri  = GR - GW - 0.01
    ro  = GR + 0.02
    ax_gauge.plot([GX + ri * np.cos(rad), GX + ro * np.cos(rad)],
                  [GY + ri * np.sin(rad), GY + ro * np.sin(rad)],
                  '-', color=WHITE, lw=0.8, alpha=0.30, zorder=4)
    display = '\u221e' if lbl == 'inf' else lbl
    lx = GX + (GR + 0.055) * np.cos(rad)
    ly = GY + (GR + 0.055) * np.sin(rad)
    ax_gauge.text(lx, ly, display, color=DIM2, fontsize=6.5,
                  fontfamily='monospace', ha='center', va='center')

be_r = np.radians(q_to_deg(1))
ax_gauge.plot([GX + (GR - GW - 0.015) * np.cos(be_r), GX + (GR + 0.025) * np.cos(be_r)],
              [GY + (GR - GW - 0.015) * np.sin(be_r), GY + (GR + 0.025) * np.sin(be_r)],
              '-', color=AMBER, lw=2.0, zorder=5)
ax_gauge.text(GX + (GR + 0.065) * np.cos(be_r),
              GY + (GR + 0.065) * np.sin(be_r),
              'Q=1', color=AMBER, fontsize=6, fontfamily='monospace',
              ha='center', va='center')

needle_r = GR - GW * 0.5
init_rad = np.radians(q_to_deg(ph['Q']))
needle_line, = ax_gauge.plot(
    [GX, GX + needle_r * np.cos(init_rad)],
    [GY, GY + needle_r * np.sin(init_rad)],
    '-', color=WHITE, lw=2.3, zorder=7)
ax_gauge.scatter([GX], [GY], s=42, c=DIM, marker='o', zorder=8)

q_text = ax_gauge.text(
    GX, GY + GR * 0.50, f'Q = {ph["Q"]:.1f}',
    color=GREEN, fontsize=21, fontweight='bold',
    fontfamily='monospace', ha='center', va='center', zorder=9)
status_txt = ax_gauge.text(
    GX, GY + GR * 0.22, 'BREAKEVEN+',
    color=GREEN, fontsize=8.5, fontfamily='monospace',
    ha='center', va='center', zorder=9)

MX = 0.62
metric_cfg = [
    ('Q FACTOR',      str(round(ph['Q'], 1)), CYAN),
    ('nTE  [m-3s]',   f'{ph["nTau"]:.2e}',    AMBER),
    ('FUSION POWER',  f'{ph["Pfus"]/1e6:.1f} MW', GREEN),
    ('PLASMA ENERGY', f'{ph["W"]/1e6:.0f} MJ',    WHITE),
    ('ALPHA HEATING', f'{ph["Palpha"]/1e6:.1f} MW', AMBER),
    ('EXTERNAL HEAT', f'{ph["Pext"]/1e6:.1f} MW',  CYAN),
]
metric_val_texts = []
for i, (lbl, val, col) in enumerate(metric_cfg):
    row_y = 0.46 - i * 0.092
    ax_gauge.text(MX, row_y, lbl,
                  color=DIM2, fontsize=5.8, fontfamily='monospace',
                  ha='left', va='bottom')
    vt = ax_gauge.text(MX, row_y - 0.034, val,
                        color=col, fontsize=10, fontweight='bold',
                        fontfamily='monospace', ha='left', va='top')
    metric_val_texts.append(vt)


# ══════════════════════════════════════════════════════════════════════════════
# PANEL 3 — Chamber Interior View
# ══════════════════════════════════════════════════════════════════════════════
ax_cham.set_facecolor('#000000')
for sp in ax_cham.spines.values():
    sp.set_color(CYAN + '28')
ax_cham.set_xticks([])
ax_cham.set_yticks([])
ax_cham.set_title(
    'Chamber Interior View  |  '
    'blue-white core (bremsstrahlung)  '
    'blue-violet pedestal (impurity lines)  '
    'pink SOL (H-alpha 656nm)  '
    'orange divertor (recycling plasma)',
    color=DIM2, fontsize=6.5, fontfamily='monospace', loc='left', pad=3)

init_img = render_chamber(state['T'], ph['Q'], 0)
im_cham  = ax_cham.imshow(
    init_img, origin='upper', aspect='auto',
    interpolation='bilinear',
    extent=[0, CHAM_W, CHAM_H, 0])
ax_cham.set_xlim(0, CHAM_W)
ax_cham.set_ylim(CHAM_H, 0)

# Annotation overlays (updated each frame)
_T_edge_init = state['T'] * 0.08
cham_core_txt = ax_cham.text(
    CHAM_W * 0.500, CHAM_H * 0.430,
    f'CORE  {state["T"]:.0f} keV',
    color='white', fontsize=7.5, fontfamily='monospace',
    ha='center', va='center', alpha=0.50, zorder=5)
cham_sol_txt = ax_cham.text(
    CHAM_W * 0.808, CHAM_H * 0.500,
    f'SOL  ~{_T_edge_init*1000:.0f} eV',
    color='#ffaac8', fontsize=6.5, fontfamily='monospace',
    ha='left', va='center', alpha=0.55, zorder=5)
ax_cham.text(
    CHAM_W * 0.500, CHAM_H * 0.910,
    'DIVERTOR',
    color=AMBER, fontsize=6.5, fontfamily='monospace',
    ha='center', va='center', alpha=0.55, zorder=5)
ax_cham.text(
    CHAM_W * 0.782, CHAM_H * 0.268,
    'LCFS',
    color=CYAN, fontsize=6.5, fontfamily='monospace',
    ha='left', va='center', alpha=0.40, zorder=5)
ax_cham.text(
    CHAM_W * 0.500, CHAM_H * 0.080,
    'W/Be first-wall tiles',
    color=DIM2, fontsize=6, fontfamily='monospace',
    ha='center', va='center', alpha=0.55, zorder=5)


# ══════════════════════════════════════════════════════════════════════════════
# PANEL 4 — Lawson Diagram
# ══════════════════════════════════════════════════════════════════════════════
style_ax(ax_law, 'Lawson Diagram')
ax_law.set_yscale('log')
ax_law.set_xlim(3, 60)
ax_law.set_ylim(1e18, 1e22)
ax_law.set_xlabel('T  (keV)', fontsize=8, fontfamily='monospace', color=WHITE)
ax_law.set_ylabel('nTE  [m-3 s]', fontsize=8, fontfamily='monospace', color=WHITE)
ax_law.grid(True, alpha=0.06, color=WHITE, lw=0.5)
ax_law.tick_params(colors=DIM2, labelsize=7)
for lbl in ax_law.get_xticklabels() + ax_law.get_yticklabels():
    lbl.set_fontfamily('monospace')

T_range = np.linspace(3.0, 60.0, 300)

nt_q1 = np.array([lawson_nt(1, t) for t in T_range])
mask1  = np.isfinite(nt_q1) & (nt_q1 > 1e17) & (nt_q1 < 1e23)
ax_law.fill_between(T_range[mask1], nt_q1[mask1], 1e22,
                     alpha=0.06, color=GREEN, zorder=1)

for qC, col, lw, lbl in [
    (0.1, '#5a6a78', 0.9, 'Q=0.1'),
    (1,   AMBER,     1.5, 'Q=1'),
    (5,   GREEN,     1.2, 'Q=5'),
    (10,  CYAN,      1.2, 'Q=10'),
]:
    nt = np.array([lawson_nt(qC, t) for t in T_range])
    mask = np.isfinite(nt) & (nt > 1e17) & (nt < 1e23)
    if mask.any():
        ax_law.plot(T_range[mask], nt[mask], '-', color=col, lw=lw, alpha=0.85, zorder=3)
        idx = np.argmin(np.abs(T_range - 23))
        if mask[idx] and 1e18 < nt[idx] < 5e21:
            ax_law.text(24, nt[idx], lbl, color=col, fontsize=6,
                        fontfamily='monospace', va='bottom', zorder=5)

op_h,  = ax_law.plot([], [], '-', color=GREEN, lw=0.8, alpha=0.32, zorder=4)
op_v,  = ax_law.plot([], [], '-', color=GREEN, lw=0.8, alpha=0.32, zorder=4)
op_dot  = ax_law.scatter([], [], s=65, c=GREEN, marker='o', zorder=6)
op_ring, = ax_law.plot([], [], 'o', mfc='none', mec=GREEN, ms=14,
                        lw=1.3, alpha=0.5, zorder=5)


# ══════════════════════════════════════════════════════════════════════════════
# PANEL 5 — Q History
# ══════════════════════════════════════════════════════════════════════════════
style_ax(ax_hist, 'Q History')
ax_hist.set_xlim(0, 99)
ax_hist.set_ylim(-0.3, 21.0)
ax_hist.set_xlabel('time', fontsize=8, fontfamily='monospace', color=WHITE)
ax_hist.set_ylabel('Q', fontsize=8, fontfamily='monospace', color=WHITE)
ax_hist.grid(True, alpha=0.05, color=WHITE, lw=0.5)
ax_hist.set_yticks([0, 1, 5, 10, 15, 20])
ax_hist.tick_params(colors=DIM2, labelsize=7, labelbottom=False)
for lbl in ax_hist.get_yticklabels():
    lbl.set_fontfamily('monospace')

ax_hist.axhline(y=1, color=AMBER, lw=1.5, ls='--', alpha=0.45, zorder=2)
ax_hist.text(2, 1.35, 'Q = 1  breakeven',
             color=AMBER, fontsize=6, fontfamily='monospace', alpha=0.7)

hist_line, = ax_hist.plot([], [], '-', color=GREEN, lw=1.9, zorder=4)
hist_fill  = [ax_hist.fill_between([], [], [], alpha=0, color=GREEN, zorder=3)]


# ══════════════════════════════════════════════════════════════════════════════
# SLIDERS
# ══════════════════════════════════════════════════════════════════════════════
ax_sT   = fig.add_axes([0.06, 0.012, 0.24, 0.013], facecolor=BG2)
ax_sN   = fig.add_axes([0.38, 0.012, 0.24, 0.013], facecolor=BG2)
ax_sTau = fig.add_axes([0.70, 0.012, 0.24, 0.013], facecolor=BG2)

sl_T   = Slider(ax_sT,   'T  (keV)',  3.0, 60.0, valinit=20.0, valfmt='%.1f', color=CYAN  + '55')
sl_N   = Slider(ax_sN,   'n (x1e19)', 0.2,  5.0, valinit=2.0,  valfmt='%.2f', color=AMBER + '55')
sl_Tau = Slider(ax_sTau, 'tauE  (s)', 0.5,  8.0, valinit=5.0,  valfmt='%.1f', color=GREEN + '55')

for sl in [sl_T, sl_N, sl_Tau]:
    sl.label.set_color(WHITE);   sl.label.set_fontsize(8);   sl.label.set_fontfamily('monospace')
    sl.valtext.set_color(CYAN);  sl.valtext.set_fontsize(8); sl.valtext.set_fontfamily('monospace')

fig.text(0.5, 0.003,
         'D-T  |  E = 17.59 MeV  |  Bosch-Hale 1992  |  V = 840 m3  ITER-class',
         ha='center', va='bottom', color=DIM, fontsize=7, fontfamily='monospace')


# ══════════════════════════════════════════════════════════════════════════════
# UPDATE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def update_flux_surfaces():
    Tnorm = min(state['T'] / 60.0, 1.0)
    qf    = min(ph['Q'] / 12.0, 1.0)
    for (ln, frac) in flux_lines:
        inner = 1.0 - frac
        r_c = int(inner * (55 + Tnorm * 130))
        g_c = int(168 + inner * 87)
        ln.set_color('#{:02x}{:02x}ff'.format(r_c, g_c))
        ln.set_alpha(0.06 + inner * (0.50 + qf * 0.15))


def update_elm():
    frame = frame_n[0]
    elm_active = elm_life[0] > 0 or np.sin(frame * 0.018) > 0.74
    if elm_active:
        ef = elm_life[0] / 22.0 if elm_life[0] > 0 else 0.26
        aE = A_MAX * 0.91
        th = np.linspace(0, 2 * np.pi, 145)
        noise = 1 + ef * 0.11 * np.sin(th * 7 + frame * 0.12)
        xE = aE * noise * np.cos(th + DLTA * np.sin(th))
        yE = aE * KAP   * noise * np.sin(th)
        elm_line.set_data(np.append(xE, xE[0]), np.append(yE, yE[0]))
        elm_line.set_alpha(ef * 0.50)
    else:
        elm_line.set_alpha(0.0)


def update_arrows():
    if quiv[0] is not None:
        quiv[0].remove()
    frame = frame_n[0]
    ang0  = (frame * 0.013) % (2 * np.pi)
    angs  = ang0 + np.arange(10) / 10.0 * 2 * np.pi
    r     = A_MAX * 0.26
    ax_c  = r * np.cos(angs)
    ay_c  = r * np.sin(angs)
    tang  = angs + np.pi / 2
    u = np.cos(tang) * 0.22
    v = np.sin(tang) * 0.22
    quiv[0] = ax_tok.quiver(
        ax_c - u * 0.5, ay_c - v * 0.5, u, v,
        color=CYAN, alpha=0.46, zorder=5,
        scale_units='xy', scale=1,
        width=0.013, headwidth=4.5, headlength=5.5)


def update_gauge():
    Q   = ph['Q']
    Qs  = '\u221e' if Q >= 100 else f'{Q:.1f}' if Q < 10 else f'{Q:.0f}'
    col = RED if Q < 1 else AMBER if Q < 5 else GREEN if Q < 10 else CYAN

    deg = q_to_deg(min(Q, 20))
    rad = np.radians(deg)
    needle_line.set_data(
        [GX, GX + needle_r * np.cos(rad)],
        [GY, GY + needle_r * np.sin(rad)])

    q_text.set_text(f'Q = {Qs}')
    q_text.set_color(col)

    if   Q >= 100: status_txt.set_text('IGNITION')
    elif Q >= 5:   status_txt.set_text('BREAKEVEN+')
    elif Q >= 1:   status_txt.set_text('NET GAIN')
    else:          status_txt.set_text('SUBCRITICAL')
    status_txt.set_color(col)

    vals = [Qs,
            f'{ph["nTau"]:.2e}',
            f'{ph["Pfus"]  / 1e6:.1f} MW',
            f'{ph["W"]     / 1e6:.0f} MJ',
            f'{ph["Palpha"]/ 1e6:.1f} MW',
            f'{ph["Pext"]  / 1e6:.1f} MW']
    colors = [col, AMBER, GREEN, WHITE, AMBER, CYAN]
    for vt, val, vc in zip(metric_val_texts, vals, colors):
        vt.set_text(val)
        vt.set_color(vc)


def update_chamber_view():
    img = render_chamber(state['T'], ph['Q'], frame_n[0])
    im_cham.set_data(img)
    T_edge = state['T'] * 0.08
    cham_core_txt.set_text(f'CORE  {state["T"]:.0f} keV')
    cham_sol_txt.set_text(f'SOL  ~{T_edge * 1000:.0f} eV')


def update_lawson():
    Q   = ph['Q']
    nt  = state['n'] * 1e19 * state['tau']
    T   = state['T']
    col = RED if Q < 1 else GREEN

    op_h.set_data([3, 60], [nt, nt])
    op_v.set_data([T, T],  [1e17, 1e23])
    op_h.set_color(col);  op_v.set_color(col)
    op_dot.set_offsets([[T, nt]]);  op_dot.set_facecolor(col)

    pulse = np.sin(frame_n[0] * 0.065) * 0.5 + 0.5
    op_ring.set_data([T], [nt])
    op_ring.set_markersize(10 + pulse * 5)
    op_ring.set_mec(col)
    op_ring.set_alpha(0.28 + pulse * 0.34)


def update_history():
    Q   = ph['Q']
    col = RED if Q < 1 else AMBER if Q < 5 else GREEN if Q < 10 else CYAN

    xs = [i for i, v in enumerate(q_hist) if v is not None]
    ys = [v for v in q_hist if v is not None]

    hist_line.set_data(xs, ys)
    hist_line.set_color(col)

    hist_fill[0].remove()
    if len(xs) > 1:
        hist_fill[0] = ax_hist.fill_between(xs, 0, ys, alpha=0.10,
                                             color=col, zorder=3)
    else:
        hist_fill[0] = ax_hist.fill_between([0], [0], [0], alpha=0, color=col)


def on_slide(_):
    state['T']   = float(sl_T.val)
    state['n']   = float(sl_N.val)
    state['tau'] = float(sl_Tau.val)
    ph.update(calc_physics(state['T'], state['n'], state['tau']))

sl_T.on_changed(on_slide)
sl_N.on_changed(on_slide)
sl_Tau.on_changed(on_slide)


# ══════════════════════════════════════════════════════════════════════════════
# ANIMATION LOOP
# ══════════════════════════════════════════════════════════════════════════════
hist_tick = [0]

def animate(_):
    frame_n[0] += 1
    frame = frame_n[0]

    if elm_life[0] > 0:
        elm_life[0] -= 1
    if frame % 115 == 0 and np.random.random() < 0.32:
        elm_life[0] = 22

    hist_tick[0] += 1
    if hist_tick[0] >= 15:
        hist_tick[0] = 0
        q_hist.pop(0)
        q_hist.append(min(ph['Q'], 20.0))

    update_flux_surfaces()
    update_elm()
    update_arrows()
    update_gauge()
    update_chamber_view()
    update_lawson()
    update_history()

    return []


anim = FuncAnimation(fig, animate, interval=55, blit=False)

plt.show()
