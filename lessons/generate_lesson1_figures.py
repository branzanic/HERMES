#!/usr/bin/env python3
"""Generate figures for HERMES Lesson 1: From the Hydrogen Atom to the Overlap Problem."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from pathlib import Path

# Dark theme matching the lesson CSS
BG = '#0d1117'
SURFACE = '#161b22'
TEXT = '#e6edf3'
MUTED = '#8b949e'
ACCENT = '#58a6ff'
ACCENT2 = '#3fb950'
ACCENT3 = '#d2a8ff'
WARN = '#d29922'
RED = '#f85149'

FIGDIR = Path(__file__).parent / 'figures'
FIGDIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': BG,
    'axes.facecolor': SURFACE,
    'axes.edgecolor': MUTED,
    'axes.labelcolor': TEXT,
    'text.color': TEXT,
    'xtick.color': TEXT,
    'ytick.color': TEXT,
    'grid.color': '#30363d',
    'grid.alpha': 0.5,
    'font.family': 'sans-serif',
    'font.size': 12,
})


def fig1_hydrogen_orbitals():
    """Radial wavefunctions R_nl(r) for 1s, 2s, 2p of hydrogen."""
    a0 = 1.0  # atomic units
    r = np.linspace(0, 15, 500)

    # Radial wavefunctions (in atomic units)
    R_1s = 2.0 * np.exp(-r)
    R_2s = (1.0 / (2 * np.sqrt(2))) * (2 - r) * np.exp(-r / 2)
    R_2p = (1.0 / (2 * np.sqrt(6))) * r * np.exp(-r / 2)
    R_3s = (2.0 / (81 * np.sqrt(3))) * (27 - 18 * r + 2 * r**2) * np.exp(-r / 3)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: R_nl(r)
    ax1.plot(r, R_1s, color=ACCENT, linewidth=2, label='$R_{10}$ (1s)')
    ax1.plot(r, R_2s, color=ACCENT2, linewidth=2, label='$R_{20}$ (2s)')
    ax1.plot(r, R_2p, color=ACCENT3, linewidth=2, label='$R_{21}$ (2p)')
    ax1.plot(r, R_3s, color=WARN, linewidth=2, label='$R_{30}$ (3s)')
    ax1.axhline(y=0, color=MUTED, linewidth=0.5)
    ax1.set_xlabel('$r / a_0$')
    ax1.set_ylabel('$R_{nl}(r)$')
    ax1.set_title('Radial Wavefunctions')
    ax1.legend(facecolor=SURFACE, edgecolor=MUTED, labelcolor=TEXT)
    ax1.set_xlim(0, 15)
    ax1.grid(True)

    # Right: r^2 |R_nl|^2 (radial probability density)
    ax2.plot(r, r**2 * R_1s**2, color=ACCENT, linewidth=2, label='1s')
    ax2.plot(r, r**2 * R_2s**2, color=ACCENT2, linewidth=2, label='2s')
    ax2.plot(r, r**2 * R_2p**2, color=ACCENT3, linewidth=2, label='2p')
    ax2.plot(r, r**2 * R_3s**2, color=WARN, linewidth=2, label='3s')
    ax2.set_xlabel('$r / a_0$')
    ax2.set_ylabel('$r^2 |R_{nl}|^2$')
    ax2.set_title('Radial Probability Density')
    ax2.legend(facecolor=SURFACE, edgecolor=MUTED, labelcolor=TEXT)
    ax2.set_xlim(0, 15)
    ax2.grid(True)

    fig.tight_layout()
    fig.savefig(FIGDIR / 'fig_hydrogen_orbitals.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  Created fig_hydrogen_orbitals.png')


def fig2_sto_vs_gto():
    """Compare STO, single GTO, and STO-3G for the 1s orbital."""
    r = np.linspace(0, 5, 500)

    # Slater 1s: (zeta^3/pi)^{1/2} * exp(-zeta*r), zeta=1 for hydrogen
    zeta = 1.0
    sto = np.sqrt(zeta**3 / np.pi) * np.exp(-zeta * r)

    # Best single GTO fit: alpha chosen to minimise overlap error
    # For H 1s, optimal alpha = 0.2709 (from Szabo & Ostlund)
    alpha_single = 0.2709
    gto_single = (2 * alpha_single / np.pi)**0.75 * np.exp(-alpha_single * r**2)

    # STO-3G: 3 Gaussians (H atom, from sto3g.gbs)
    exps = [3.42525091, 0.62353024, 0.16885540]
    coefs = [0.15432897, 0.53532814, 0.44463454]
    # Each primitive is normalised: N = (2a/pi)^{3/4}
    sto3g = np.zeros_like(r)
    for a, c in zip(exps, coefs):
        N = (2 * a / np.pi)**0.75
        sto3g += c * N * np.exp(-a * r**2)
    # Normalise the contraction
    # (already approximately normalised, but let's be exact)
    from scipy.integrate import quad
    norm2, _ = quad(lambda x: (sum(c * (2*a/np.pi)**0.75 * np.exp(-a*x**2)
                                   for a, c in zip(exps, coefs)))**2 * 4*np.pi*x**2, 0, 50)
    sto3g /= np.sqrt(norm2)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, sto, color=ACCENT, linewidth=2.5, label='STO: $e^{-r}$')
    ax.plot(r, gto_single, color=RED, linewidth=2, linestyle='--', label=r'Single GTO: $e^{-0.27r^2}$')
    ax.plot(r, sto3g, color=ACCENT2, linewidth=2, linestyle='-.', label='STO-3G: 3 GTOs')
    ax.set_xlabel('$r / a_0$')
    ax.set_ylabel('$\\phi(r)$ (normalised)')
    ax.set_title('Slater vs Gaussian Basis Functions (1s hydrogen)')
    ax.legend(facecolor=SURFACE, edgecolor=MUTED, labelcolor=TEXT, fontsize=11)
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.05, 0.65)
    ax.grid(True)

    # Annotate the cusp issue
    ax.annotate('Cusp at $r=0$\n(GTOs miss this)', xy=(0.05, 0.56), xytext=(1.2, 0.55),
                arrowprops=dict(arrowstyle='->', color=WARN, lw=1.5),
                color=WARN, fontsize=10,
                bbox=dict(boxstyle='round,pad=0.3', facecolor=SURFACE, edgecolor=WARN, alpha=0.9))

    fig.tight_layout()
    fig.savefig(FIGDIR / 'fig_sto_vs_gto.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  Created fig_sto_vs_gto.png')


def fig3_basis_comparison():
    """Schematic comparing STO-3G (10 functions) vs def2-SV(P) (28 functions) for NO."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    # STO-3G: 5 functions per atom
    sto3g_shells = {
        'N': [('1s', 1, ACCENT), ('2s', 1, ACCENT2), ('2p', 3, ACCENT3)],
        'O': [('1s', 1, ACCENT), ('2s', 1, ACCENT2), ('2p', 3, ACCENT3)],
    }

    # def2-SV(P): 14 functions per atom
    def2_shells = {
        'N': [('1s', 1, ACCENT), ('2s', 1, ACCENT2), ('3s', 1, ACCENT2),
               ('2p', 3, ACCENT3), ('3p', 3, ACCENT3), ('3d', 6, WARN)],
        'O': [('1s', 1, ACCENT), ('2s', 1, ACCENT2), ('3s', 1, ACCENT2),
               ('2p', 3, ACCENT3), ('3p', 3, ACCENT3), ('3d', 6, WARN)],
    }

    def draw_shells(ax, shells_dict, title, total):
        y = 0
        labels_drawn = set()
        for atom in ['N', 'O']:
            ax.text(-0.5, y + len(shells_dict[atom]) / 2 - 0.5, atom,
                    fontsize=16, fontweight='bold', color=TEXT, ha='center', va='center')
            for shell_name, count, color in shells_dict[atom]:
                for i in range(count):
                    label = shell_name[1] if shell_name not in labels_drawn else None
                    rect = plt.Rectangle((i * 0.8, y), 0.7, 0.7,
                                        facecolor=color, edgecolor=TEXT, alpha=0.7, linewidth=1)
                    ax.add_patch(rect)
                    ax.text(i * 0.8 + 0.35, y + 0.35, shell_name,
                           fontsize=7, ha='center', va='center', color=BG, fontweight='bold')
                labels_drawn.add(shell_name)
                y += 1
            y += 0.5  # gap between atoms

        ax.set_xlim(-1.5, 6)
        ax.set_ylim(-0.5, y + 0.5)
        ax.set_title(f'{title}\n({total} basis functions)', fontsize=13)
        ax.set_aspect('equal')
        ax.axis('off')

    draw_shells(ax1, sto3g_shells, 'STO-3G (minimal)', 10)
    draw_shells(ax2, def2_shells, 'def2-SV(P) (split-valence + polarisation)', 28)

    fig.suptitle('Basis Set Comparison for NO', fontsize=15, color=TEXT, y=0.98)
    fig.tight_layout()
    fig.savefig(FIGDIR / 'fig_basis_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  Created fig_basis_comparison.png')


def fig4_overlap_matrix():
    """Heatmap of the overlap matrix from NO/STO-3G."""
    # Load data
    try:
        data = np.load('lessons/hf_data_NO_sto3g.npz', allow_pickle=True)
        S = data['S']
        labels = list(data['labels'])
    except FileNotFoundError:
        print('  WARNING: hf_data_NO_sto3g.npz not found, using placeholder')
        return

    fig, ax = plt.subplots(figsize=(8, 7))
    n = S.shape[0]

    # Use a diverging colormap
    vmax = np.max(np.abs(S))
    im = ax.imshow(S, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')

    # Add text annotations
    for i in range(n):
        for j in range(n):
            val = S[i, j]
            color = BG if abs(val) > 0.4 else TEXT
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                   fontsize=8, color=color, fontweight='bold' if i == j else 'normal')

    # Labels
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    # Clean up labels
    clean_labels = [l.replace('_', ' ') for l in labels]
    ax.set_xticklabels(clean_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(clean_labels, fontsize=9)
    ax.set_title('Overlap Matrix $\\mathbf{S}$ — NO / STO-3G\n'
                 'Diagonal = 1.00 (normalised), Off-diagonal $\\neq$ 0 (non-orthogonal!)',
                 fontsize=12)

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, label='$S_{ij}$')
    cbar.ax.yaxis.label.set_color(TEXT)
    cbar.ax.tick_params(colors=TEXT)

    # Highlight inter-atomic block
    ax.axhline(y=4.5, color=WARN, linewidth=2, linestyle='--', alpha=0.7)
    ax.axvline(x=4.5, color=WARN, linewidth=2, linestyle='--', alpha=0.7)
    ax.text(7.5, 2, 'N-O inter-atomic\noverlap', color=WARN, fontsize=9, ha='center',
            bbox=dict(facecolor=SURFACE, edgecolor=WARN, alpha=0.8, boxstyle='round,pad=0.3'))

    fig.tight_layout()
    fig.savefig(FIGDIR / 'fig_overlap_matrix.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  Created fig_overlap_matrix.png')


def fig5_scf_convergence():
    """SCF energy convergence for H2O/STO-3G."""
    try:
        data = np.load('lessons/hf_data_H2O_sto3g.npz', allow_pickle=True)
        energies = data['energies']
    except FileNotFoundError:
        print('  WARNING: hf_data_H2O_sto3g.npz not found, using placeholder')
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    iters = np.arange(1, len(energies) + 1)

    # Left: absolute energy
    ax1.plot(iters, energies, 'o-', color=ACCENT, linewidth=2, markersize=6)
    ax1.axhline(y=energies[-1], color=ACCENT2, linewidth=1, linestyle='--', alpha=0.7,
                label=f'Converged: {energies[-1]:.6f} Eh')
    ax1.set_xlabel('SCF Iteration')
    ax1.set_ylabel('Total Energy (Eh)')
    ax1.set_title('SCF Convergence — H$_2$O / STO-3G')
    ax1.legend(facecolor=SURFACE, edgecolor=MUTED, labelcolor=TEXT)
    ax1.grid(True)

    # Right: energy change (log scale)
    if len(energies) > 1:
        dE = np.abs(np.diff(energies))
        ax2.semilogy(iters[1:], dE, 'o-', color=ACCENT3, linewidth=2, markersize=6)
        ax2.axhline(y=1e-10, color=RED, linewidth=1, linestyle='--', alpha=0.7,
                    label='Convergence threshold')
        ax2.set_xlabel('SCF Iteration')
        ax2.set_ylabel('$|\\Delta E|$ (Eh)')
        ax2.set_title('Energy Change per Iteration')
        ax2.legend(facecolor=SURFACE, edgecolor=MUTED, labelcolor=TEXT)
        ax2.grid(True)

    fig.tight_layout()
    fig.savefig(FIGDIR / 'fig_scf_convergence.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  Created fig_scf_convergence.png')


def fig6_spherical_harmonics():
    """3D surface plots of real spherical harmonics for s, p, d orbitals."""
    from scipy.special import sph_harm

    theta = np.linspace(0, np.pi, 100)
    phi = np.linspace(0, 2 * np.pi, 100)
    THETA, PHI = np.meshgrid(theta, phi)

    # Real combinations of spherical harmonics used in chemistry
    # Returns (label, Y_real(theta, phi)) tuples
    def real_harmonics():
        Y00 = sph_harm(0, 0, PHI, THETA).real  # s
        Y10 = sph_harm(0, 1, PHI, THETA).real   # pz
        Y11c = np.sqrt(2) * sph_harm(1, 1, PHI, THETA).real   # px (cos component)
        Y11s = np.sqrt(2) * (-sph_harm(1, 1, PHI, THETA).imag)  # py (sin component)
        Y20 = sph_harm(0, 2, PHI, THETA).real   # dz2
        Y21c = np.sqrt(2) * sph_harm(1, 2, PHI, THETA).real   # dxz
        Y21s = np.sqrt(2) * (-sph_harm(1, 2, PHI, THETA).imag)  # dyz
        Y22c = np.sqrt(2) * sph_harm(2, 2, PHI, THETA).real   # dx2-y2
        Y22s = np.sqrt(2) * (-sph_harm(2, 2, PHI, THETA).imag)  # dxy
        return [
            ('s', Y00),
            ('$p_z$', Y10), ('$p_x$', Y11c), ('$p_y$', Y11s),
            ('$d_{z^2}$', Y20), ('$d_{xz}$', Y21c), ('$d_{yz}$', Y21s),
            ('$d_{x^2-y^2}$', Y22c), ('$d_{xy}$', Y22s),
        ]

    harmonics = real_harmonics()

    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor(BG)

    # Layout: row 1 = s (1), row 2 = p (3), row 3 = d (5)
    # Use a grid: 3 rows, 5 columns
    positions = [
        (0, 2),                          # s centred
        (1, 1), (1, 2), (1, 3),         # p
        (2, 0), (2, 1), (2, 2), (2, 3), (2, 4),  # d
    ]

    pos_colors = [ACCENT] + [ACCENT2]*3 + [ACCENT3]*5
    neg_colors = [ACCENT] + [ACCENT2]*3 + [ACCENT3]*5
    # Use distinct positive/negative lobe colours
    POS_COL = '#58a6ff'  # blue for positive
    NEG_COL = '#f85149'  # red for negative

    for idx, ((label, Y), (row, col)) in enumerate(zip(harmonics, positions)):
        ax = fig.add_subplot(3, 5, row * 5 + col + 1, projection='3d')
        ax.set_facecolor(BG)

        R = np.abs(Y)
        X = R * np.sin(THETA) * np.cos(PHI)
        Z_cart = R * np.sin(THETA) * np.sin(PHI)
        Y_cart = R * np.cos(THETA)

        # Colour by sign of Y: shape (M, N, 4) RGBA array
        from matplotlib.colors import to_rgba
        pos_rgba = np.array(to_rgba(POS_COL, alpha=0.7))
        neg_rgba = np.array(to_rgba(NEG_COL, alpha=0.7))
        mask = Y >= 0
        fc = np.where(mask[..., np.newaxis], pos_rgba, neg_rgba)

        ax.plot_surface(X, Y_cart, Z_cart, facecolors=fc, rstride=2, cstride=2,
                        linewidth=0, antialiased=True)

        maxr = np.max(R) * 1.1 if np.max(R) > 0 else 0.5
        ax.set_xlim(-maxr, maxr)
        ax.set_ylim(-maxr, maxr)
        ax.set_zlim(-maxr, maxr)
        ax.set_title(label, fontsize=14, pad=-5)
        ax.axis('off')
        ax.view_init(elev=20, azim=30)

    # Add row labels
    fig.text(0.02, 0.83, '$\\ell = 0$', fontsize=14, color=MUTED, va='center', ha='left')
    fig.text(0.02, 0.50, '$\\ell = 1$', fontsize=14, color=MUTED, va='center', ha='left')
    fig.text(0.02, 0.17, '$\\ell = 2$', fontsize=14, color=MUTED, va='center', ha='left')

    # Legend for lobe signs
    fig.text(0.85, 0.92, '+ lobe', fontsize=11, color=POS_COL, ha='left')
    fig.text(0.85, 0.88, '- lobe', fontsize=11, color=NEG_COL, ha='left')

    fig.suptitle('Real Spherical Harmonics $Y_l^m(\\theta, \\varphi)$',
                 fontsize=16, color=TEXT, y=0.98)
    fig.subplots_adjust(wspace=0.05, hspace=0.15, top=0.92, bottom=0.02, left=0.05, right=0.95)
    fig.savefig(FIGDIR / 'fig_spherical_harmonics.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('  Created fig_spherical_harmonics.png')


def fig7_hydrogen_full_orbitals():
    """2D cross-section plots of all hydrogen orbitals from 1s to 3d.

    Shows ψ_{nlm}(r,θ,φ) = R_{nl}(r) × Y_l^m(θ,φ) as colour-mapped slices
    through the appropriate plane for each orbital.
    """
    from matplotlib.colors import LinearSegmentedColormap

    # Custom diverging colormap: red → dark background → blue
    dark_div = LinearSegmentedColormap.from_list(
        'dark_div', [RED, BG, ACCENT], N=256)

    # --- Radial wavefunctions R_{nl}(r) in atomic units ---
    def R_nl(n, l, r):
        if n == 1 and l == 0:
            return 2.0 * np.exp(-r)
        if n == 2 and l == 0:
            return 1.0 / (2 * np.sqrt(2)) * (2 - r) * np.exp(-r / 2)
        if n == 2 and l == 1:
            return 1.0 / (2 * np.sqrt(6)) * r * np.exp(-r / 2)
        if n == 3 and l == 0:
            return 2.0 / (81 * np.sqrt(3)) * (27 - 18*r + 2*r**2) * np.exp(-r / 3)
        if n == 3 and l == 1:
            return 4.0 / (81 * np.sqrt(6)) * (6 - r) * r * np.exp(-r / 3)
        if n == 3 and l == 2:
            return 4.0 / (81 * np.sqrt(30)) * r**2 * np.exp(-r / 3)
        return np.zeros_like(r)

    # --- Real spherical harmonics Y(x,y,z,r) in Cartesian form ---
    c1 = 1.0 / (2 * np.sqrt(np.pi))
    c_p = np.sqrt(3.0 / (4 * np.pi))
    c_d0 = 0.25 * np.sqrt(5.0 / np.pi)
    c_d1 = 0.5 * np.sqrt(15.0 / np.pi)
    c_d2 = 0.25 * np.sqrt(15.0 / np.pi)

    def Y_s(x, y, z, r):    return c1 * np.ones_like(r)
    def Y_pz(x, y, z, r):   return c_p * z / r
    def Y_px(x, y, z, r):   return c_p * x / r
    def Y_py(x, y, z, r):   return c_p * y / r
    def Y_dz2(x, y, z, r):  return c_d0 * (2*z**2 - x**2 - y**2) / r**2
    def Y_dxz(x, y, z, r):  return c_d1 * x * z / r**2
    def Y_dyz(x, y, z, r):  return c_d1 * y * z / r**2
    def Y_dx2y2(x, y, z, r): return c_d2 * (x**2 - y**2) / r**2
    def Y_dxy(x, y, z, r):  return c_d1 * x * y / r**2

    # Orbital definitions grouped by row:
    #   (label, n, l, Y_func, plane)
    # plane determines which 2D slice to show
    rows = [
        # Row 0: n=1
        [('1s', 1, 0, Y_s, 'xz')],
        # Row 1: n=2
        [('2s',      2, 0, Y_s,  'xz'),
         ('$2p_y$',  2, 1, Y_py, 'yz'),
         ('$2p_z$',  2, 1, Y_pz, 'xz'),
         ('$2p_x$',  2, 1, Y_px, 'xz')],
        # Row 2: n=3, l=0,1
        [('3s',      3, 0, Y_s,  'xz'),
         ('$3p_y$',  3, 1, Y_py, 'yz'),
         ('$3p_z$',  3, 1, Y_pz, 'xz'),
         ('$3p_x$',  3, 1, Y_px, 'xz')],
        # Row 3: n=3, l=2
        [('$3d_{xy}$',        3, 2, Y_dxy,   'xy'),
         ('$3d_{yz}$',        3, 2, Y_dyz,   'yz'),
         ('$3d_{z^2}$',       3, 2, Y_dz2,   'xz'),
         ('$3d_{xz}$',        3, 2, Y_dxz,   'xz'),
         ('$3d_{x^2\\!-\\!y^2}$', 3, 2, Y_dx2y2, 'xy')],
    ]
    plot_ranges = [6, 14, 24, 24]  # spatial range per row (a₀)

    ncols = 5
    nrows = 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 16))
    fig.patch.set_facecolor(BG)

    plane_labels = {
        'xz': ('$x/a_0$', '$z/a_0$'),
        'yz': ('$y/a_0$', '$z/a_0$'),
        'xy': ('$x/a_0$', '$y/a_0$'),
    }

    for row_idx, (row_orbs, rng) in enumerate(zip(rows, plot_ranges)):
        n_orbs = len(row_orbs)
        start_col = (ncols - n_orbs) // 2

        # Hide unused axes
        for col in range(ncols):
            axes[row_idx, col].set_facecolor(BG)
            if col < start_col or col >= start_col + n_orbs:
                axes[row_idx, col].axis('off')

        for orb_idx, (name, n, l, Y_func, plane) in enumerate(row_orbs):
            col = start_col + orb_idx
            ax = axes[row_idx, col]

            # 2D grid in the chosen plane
            Ng = 400
            v = np.linspace(-rng, rng, Ng)
            V1, V2 = np.meshgrid(v, v)

            if plane == 'xz':
                x, y, z = V1, np.zeros_like(V1), V2
            elif plane == 'yz':
                x, y, z = np.zeros_like(V1), V1, V2
            else:  # xy
                x, y, z = V1, V2, np.zeros_like(V1)

            r = np.sqrt(x**2 + y**2 + z**2)
            r_safe = np.where(r < 1e-12, 1e-12, r)

            psi = R_nl(n, l, r) * Y_func(x, y, z, r_safe)

            vmax = np.max(np.abs(psi)) * 0.85
            if vmax < 1e-15:
                vmax = 1.0

            ax.imshow(psi, extent=[-rng, rng, -rng, rng], origin='lower',
                      cmap=dark_div, vmin=-vmax, vmax=vmax, aspect='equal',
                      interpolation='bilinear')

            ax.set_title(name, fontsize=14, pad=6)
            xl, yl = plane_labels[plane]
            ax.set_xlabel(xl, fontsize=9)
            ax.set_ylabel(yl, fontsize=9)
            ax.tick_params(labelsize=7, colors=MUTED)

            # Subtle crosshair at origin
            ax.axhline(0, color=MUTED, linewidth=0.3, alpha=0.4)
            ax.axvline(0, color=MUTED, linewidth=0.3, alpha=0.4)

    # Row group labels on the left
    fig.text(0.01, 0.88, '$n = 1$', fontsize=14, color=MUTED, va='center', ha='left')
    fig.text(0.01, 0.67, '$n = 2$', fontsize=14, color=MUTED, va='center', ha='left')
    fig.text(0.01, 0.44, '$n = 3,\\; \\ell \\leq 1$', fontsize=13, color=MUTED, va='center', ha='left')
    fig.text(0.01, 0.19, '$n = 3,\\; \\ell = 2$', fontsize=13, color=MUTED, va='center', ha='left')

    # Legend text
    fig.text(0.92, 0.96, '+ (blue)', fontsize=10, color=ACCENT, ha='left')
    fig.text(0.92, 0.935, '- (red)', fontsize=10, color=RED, ha='left')

    fig.suptitle(
        'Hydrogen Atom Wavefunctions  '
        '$\\psi_{nlm} = R_{nl}(r) \\times Y_l^m(\\theta, \\varphi)$',
        fontsize=16, color=TEXT, y=0.995)
    fig.subplots_adjust(wspace=0.35, hspace=0.35, top=0.94, bottom=0.04,
                        left=0.06, right=0.97)
    fig.savefig(FIGDIR / 'fig_hydrogen_full_orbitals.png', dpi=150,
                bbox_inches='tight')
    plt.close(fig)
    print('  Created fig_hydrogen_full_orbitals.png')


if __name__ == '__main__':
    print('Generating Lesson 1 figures...')
    fig1_hydrogen_orbitals()
    fig2_sto_vs_gto()
    fig3_basis_comparison()
    fig4_overlap_matrix()
    fig5_scf_convergence()
    fig6_spherical_harmonics()
    fig7_hydrogen_full_orbitals()
    print('Done!')
