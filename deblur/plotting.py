"""Figure style shared by the experiments."""

# One fixed color per prior (categorical slots 1-4) plus a marker, so color is never the only cue.
STYLE = {
    "tikhonov": ("#2a78d6", "o"),
    "huber": ("#eb6834", "s"),
    "tv": ("#1baf7a", "^"),
    "hyper_laplacian": ("#eda100", "D"),
}
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def to_image(t):
    """First image of a (B, C, H, W) tensor as an (H, W, C) array in [0, 1] for imshow / imsave."""
    return t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
