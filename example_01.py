from truss2d import Nodes, Bars, PlotSettings, solve_truss, plot_truss
import numpy as np

nodes = Nodes(
    coordinates=np.array([
        [0, 4], 
        [3, 4], 
        [0, 0], 
        [3, 0], 
        [6, 0]
    ], dtype=float),

    forces=np.array([
        [0,     0],
        [10000, 0],
        [0,     0],
        [10000, 270],
        [0,     0]
    ], dtype=float),
    boundary_conditions=np.array([0, 1, 4, 8, 9])  # 0-based DOF indices
)

bars = Bars(
    connectivity=np.array([
        [0,1],
        [0,2],
        [2,1],
        [1,3],
        [1,4],
        [2,3],
        [3,4]
    ]),
    E=np.full(7, 2e11), 
    A=np.full(7, 1e-5) 
)

result = solve_truss(nodes, bars)
result.print_summary(nodes.boundary_conditions)
result.print_summary(nodes.boundary_conditions)

# Custom settings
plot_truss(nodes, bars, result, PlotSettings(
    scale=10,                  # deformation amplification
    force_scale=None,          # None = auto-scale arrows
    cmap="coolwarm",           # stress colormap
    figsize=(10, 7),
    bar_linewidth=2.5,
    undeformed_alpha=0.3,
    node_color="black",
    node_fontsize=10,
    force_color="green",
    arrow_width=0.009,
    support_symbol_size=0.2,   # tune to match truss scale
))