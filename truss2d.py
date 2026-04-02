import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve, eigsh
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from dataclasses import dataclass

# -------------------------
# Data structures (Default settings)
# -------------------------
@dataclass
class PlotSettings:
    scale: float = 10.0
    force_scale: float = None  # auto
    figsize: tuple = (8, 6)
    cmap: str = "coolwarm"
    node_color: str = "black"
    force_color: str = "green"
    undeformed_alpha: float = 0.4
    bar_linewidth: float = 2.0
    node_fontsize: int = 10
    arrow_width: float = 0.009
    support_symbol_size: float = 0.2

@dataclass
class TrussResult:
    displacements: np.ndarray
    stress: np.ndarray
    strain: np.ndarray
    axial_force: np.ndarray
    reactions: np.ndarray

    def print_summary(self, boundary_conditions):
        print("\nDisplacements:\n", self.displacements)
        print("\nReactions:\n", self.reactions[boundary_conditions])
        print("\nStress per bar:\n", self.stress)
        print("\nStrain per bar:\n", self.strain)
        print("\nAxial forces:\n", self.axial_force)

# -------------------------
# Data structures (Engine)
# -------------------------
@dataclass
class Geometry:
    dx: np.ndarray
    dy: np.ndarray
    L: np.ndarray
    c: np.ndarray
    s: np.ndarray

@dataclass
class Nodes:
    coordinates: np.ndarray
    forces: np.ndarray  # [mag, angle_deg]
    boundary_conditions: np.ndarray

    def __post_init__(self):
        n = self.coordinates.shape[0]
        assert self.forces.shape == (n, 2)
        assert np.all(self.boundary_conditions < 2*n)
        assert len(np.unique(self.boundary_conditions)) == len(self.boundary_conditions)

    @property
    def n(self):
        return self.coordinates.shape[0]

@dataclass
class Bars:
    connectivity: np.ndarray
    E: np.ndarray
    A: np.ndarray

    def __post_init__(self):
        m = self.connectivity.shape[0]
        assert self.E.shape == (m,)
        assert self.A.shape == (m,)

    @property
    def n(self):
        return self.connectivity.shape[0]

# -------------------------
# Helpers
# -------------------------
def sind(deg): return np.sin(np.deg2rad(deg))
def cosd(deg): return np.cos(np.deg2rad(deg))

def force_components(forces):
    fx = forces[:, 0] * cosd(forces[:, 1])
    fy = forces[:, 0] * sind(forces[:, 1])
    return fx, fy

# -------------------------
# Geometry
# -------------------------
def compute_geometry(nodes, bars):
    coords = nodes.coordinates
    conn = bars.connectivity

    dx = coords[conn[:,1],0] - coords[conn[:,0],0]
    dy = coords[conn[:,1],1] - coords[conn[:,0],1]
    L = np.sqrt(dx**2 + dy**2)

    if np.any(L == 0):
        raise ValueError("Zero-length element detected")

    c = dx / L
    s = dy / L

    return Geometry(dx, dy, L, c, s)

# -------------------------
# Assembly
# -------------------------
def assemble_stiffness(nodes, bars, geom):
    ndof = 2 * nodes.n
    K = lil_matrix((ndof, ndof))

    for i in range(bars.n):
        n1, n2 = bars.connectivity[i]
        gdl = [2*n1, 2*n1+1, 2*n2, 2*n2+1]

        c, s = geom.c[i], geom.s[i]
        factor = bars.E[i] * bars.A[i] / geom.L[i]

        k = factor * np.array([
            [ c*c,  c*s, -c*c, -c*s],
            [ c*s,  s*s, -c*s, -s*s],
            [-c*c, -c*s,  c*c,  c*s],
            [-c*s, -s*s,  c*s,  s*s]
        ])

        for a in range(4):
            for b in range(4):
                K[gdl[a], gdl[b]] += k[a, b]

    return K.tocsr()

def assemble_force_vector(nodes):
    F = np.zeros(2 * nodes.n)
    fx, fy = force_components(nodes.forces)
    F[0::2], F[1::2] = fx, fy
    return F

# -------------------------
# Solve
# -------------------------
def solve_system(K, F, bc):
    ndof = len(F)
    free = np.setdiff1d(np.arange(ndof), bc)
    Kf = K[free][:, free]
    Ff = F[free]

    if Kf.shape[0] < 200:
        lam_min = np.min(np.linalg.eigvalsh(Kf.toarray()))
    else:
        lam_min = eigsh(Kf, k=1, which='SM', return_eigenvectors=False)[0]

    if lam_min <= 0:
        raise ValueError("Unstable structure (non-positive definite stiffness)")

    Uf = spsolve(Kf, Ff)

    res = np.linalg.norm(Kf @ Uf - Ff)
    if res > 1e-6 * np.linalg.norm(Ff):
        raise ValueError(f"Poor numerical solution (residual={res:.2e})")

    U = np.zeros(ndof)
    U[free] = Uf
    return U

# -------------------------
# Solver pipeline
# -------------------------
def solve_truss(nodes, bars):
    geom = compute_geometry(nodes, bars)
    K = assemble_stiffness(nodes, bars, geom)
    F = assemble_force_vector(nodes)

    U = solve_system(K, F, nodes.boundary_conditions)

    stress, strain, axial_force, reactions = compute_results(
        nodes, bars, geom, K, U, F
    )

    return TrussResult(U, stress, strain, axial_force, reactions)

# -------------------------
# Post-processing
# -------------------------
def compute_results(nodes, bars, geom, K, U, F):
    n1, n2 = bars.connectivity[:,0], bars.connectivity[:,1]

    du = U[2*n2] - U[2*n1]
    dv = U[2*n2+1] - U[2*n1+1]

    strain = (geom.c * du + geom.s * dv) / geom.L
    stress = bars.E * strain
    axial_force = stress * bars.A
    reactions = K @ U - F

    return stress, strain, axial_force, reactions

# -------------------------
# Visualization
# -------------------------
def plot_truss(nodes, bars, result, settings=None):
    s = settings or PlotSettings()

    coords = nodes.coordinates
    conn = bars.connectivity
    coords_def = coords + s.scale * result.displacements.reshape(-1, 2)
    stress = result.stress

    fig, ax = plt.subplots(figsize=s.figsize)

    # --- robust colormap ---
    max_abs = np.max(np.abs(stress))
    if max_abs < 1e-14:
        norm = mcolors.Normalize(vmin=-1, vmax=1)
    else:
        norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

    cmap = mpl.colormaps[s.cmap]

    # --- bars ---
    for idx, (i, j) in enumerate(conn):
        color = cmap(norm(stress[idx]))

        # undeformed
        ax.plot([coords[i,0], coords[j,0]],
                [coords[i,1], coords[j,1]],
                '--', color=color, alpha=s.undeformed_alpha)

        # deformed
        ax.plot([coords_def[i,0], coords_def[j,0]],
                [coords_def[i,1], coords_def[j,1]],
                color=color, linewidth=s.bar_linewidth)

    # --- nodes ---
    ax.scatter(coords_def[:,0], coords_def[:,1],
               color=s.node_color, zorder=5)

    for i, (x, y) in enumerate(coords_def):
        ax.text(x, y, f"{i+1}", fontsize=s.node_fontsize)

    # --- forces (auto-scale) ---
    if s.force_scale is None:
        maxL = np.max(np.linalg.norm(coords, axis=1))
        maxF = np.max(nodes.forces[:,0]) + 1e-12
        scale = 0.1 * maxL / maxF
    else:
        scale = s.force_scale

    fx, fy = force_components(nodes.forces)

    ax.quiver(coords[:,0], coords[:,1],
              fx*scale, fy*scale,
              color=s.force_color,
              angles='xy', scale_units='xy', scale=1,
              width=s.arrow_width,
              label="Forces")

    # --- supports ---
    plot_supports(ax, nodes, s.support_symbol_size)

    # --- colorbar ---
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                 ax=ax, label="Stress")

    ax.set_title(f"Truss Deformation (scale={s.scale})")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.axis("equal")
    ax.grid(False)
    ax.legend()

    plt.show()

def classify_supports(nodes: Nodes):
    bc = nodes.boundary_conditions
    supports = {}

    for i in range(nodes.n):
        x_fixed = (2*i) in bc
        y_fixed = (2*i+1) in bc

        if x_fixed and y_fixed:
            supports[i] = "pin"
        elif x_fixed:
            supports[i] = "roller_x"
        elif y_fixed:
            supports[i] = "roller_y"

    return supports

def plot_supports(ax, nodes: Nodes, symbol_size: float = 0.2):
    supports = classify_supports(nodes)
    coords = nodes.coordinates

    for node_idx, support_type in supports.items():
        x, y = coords[node_idx]

        if support_type == "pin":
            # Triangle pointing down
            triangle = plt.Polygon([
                [x,               y],
                [x - symbol_size, y - symbol_size],
                [x + symbol_size, y - symbol_size]
            ], closed=True, fill=True, facecolor="lightgray",
               edgecolor="black", linewidth=1.5, zorder=4)
            ax.add_patch(triangle)
            # Hatch line at base
            ax.plot([x - symbol_size, x + symbol_size],
                    [y - symbol_size, y - symbol_size],
                    color="black", linewidth=1.5, zorder=4)

        elif support_type == "roller_x":
            # Circle on the left, free to move vertically
            circle = plt.Circle((x - symbol_size, y),
                                 symbol_size * 0.4,
                                 fill=True, facecolor="lightgray",
                                 edgecolor="black", linewidth=1.5, zorder=4)
            ax.add_patch(circle)
            ax.plot([x - symbol_size * 1.5, x - symbol_size * 1.5],
                    [y - symbol_size,        y + symbol_size],
                    color="black", linewidth=1.5, zorder=4)

        elif support_type == "roller_y":
            # Circle below, free to move horizontally
            circle = plt.Circle((x, y - symbol_size),
                                 symbol_size * 0.4,
                                 fill=True, facecolor="lightgray",
                                 edgecolor="black", linewidth=1.5, zorder=4)
            ax.add_patch(circle)
            ax.plot([x - symbol_size, x + symbol_size],
                    [y - symbol_size * 1.5, y - symbol_size * 1.5],
                    color="black", linewidth=1.5, zorder=4)