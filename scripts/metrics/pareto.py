import os
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path

# =========================================================
# OUTPUT DIRECTORY
# =========================================================
OUTDIR = Path("data/metrics/pareto")
OUTDIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# COLORS
# =========================================================
POWDER_BLUE = "#86B3D7"   # Pareto-optimal
ICE_BLUE = "#EAF5FC"      # non Pareto
DEEP_BLUE = "#416885"      # MALMR border

# =========================================================
# FONT
# =========================================================
quicksand_font = Path.home() / "Library" / "Fonts" / "Quicksand-VariableFont_wght.ttf"
if quicksand_font.exists():
    # Register the local font file explicitly so PDF export does not depend on
    # Matplotlib/fontconfig cache discovery.
    font_manager.fontManager.addfont(quicksand_font)

available_fonts = {f.name for f in font_manager.fontManager.ttflist}
if "Quicksand" in available_fonts:
    print("Using 'Quicksand' font for plots.")
    plt.rcParams["font.family"] = "Quicksand"

# =========================================================
# GLOBAL STYLE
# =========================================================
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.linewidth"] = 0.8

TITLE_SIZE = 30
AXIS_SIZE = 16
TICK_SIZE = 16
LABEL_SIZE = 14
MARKER_SIZE = 250
MALMR_MARKER_SIZE = 500

# =========================================================
# METHODS / LABELS / MARKERS
# =========================================================
METHODS = ["MALMR", "MMR", "xQuAD", "RxQuAD", "Random"]

LABELS = {
    "MALMR": "MALMR",
    "MMR": "MMR",
    "xQuAD": "xQ",
    "RxQuAD": "RxQ",
    "Random": "Rnd",
}

MARKERS = {
    "MALMR": "*",   # star
    "MMR": "o",     # circle
    "xQuAD": "o",   # circle
    "RxQuAD": "o",  # circle
    "Random": "o",  # circle
}

# =========================================================
# NDCG@10 (x-axis)
# =========================================================
ndcg_data = {
    "quartiles": {
        "ItemKNN": {
            "MALMR": 0.01025,
            "MMR": 0.01072,
            "xQuAD": 0.00967,
            "RxQuAD": 0.00946,
            "Random": 0.00731,
        },
        "UserKNN": {
            "MALMR": 0.00974,
            "MMR": 0.01121,
            "xQuAD": 0.01076,
            "RxQuAD": 0.01000,
            "Random": 0.00568,
        },
    },
    "leastpop_interactions_10pct": {
        "ItemKNN": {
            "MALMR": 0.05133,
            "MMR": 0.05763,
            "xQuAD": 0.05431,
            "RxQuAD": 0.05713,
            "Random": 0.04980,
        },
        "UserKNN": {
            "MALMR": 0.07681,
            "MMR": 0.08045,
            "xQuAD": 0.07677,
            "RxQuAD": 0.08007,
            "Random": 0.07885,
        },
    },
    "leastpop_recommendations": {
        "ItemKNN": {
            "MALMR": 0.00905,
            "MMR": 0.01287,
            "xQuAD": 0.01345,
            "RxQuAD": 0.01391,
            "Random": 0.01085,
        },
        "UserKNN": {
            "MALMR": 0.01280,
            "MMR": 0.01409,
            "xQuAD": 0.01479,
            "RxQuAD": 0.01520,
            "Random": 0.01331,
        },
    },
}

# =========================================================
# EXPOSURE COUNTS / UPPER BOUNDS
# y-axis = count / upper_bound
# =========================================================
exposure_data = {
    "quartiles": {
        "ItemKNN": {
            "top10": {
                "MALMR": (20, 49),
                "MMR": (14, 49),
                "xQuAD": (13, 49),
                "RxQuAD": (15, 49),
                "Random": (24, 49),
            },
            "top5": {
                "MALMR": (12, 46),
                "MMR": (1, 46),
                "xQuAD": (1, 46),
                "RxQuAD": (1, 46),
                "Random": (12, 46),
            },
        },
        "UserKNN": {
            "top10": {
                "MALMR": (31, 61),
                "MMR": (13, 61),
                "xQuAD": (11, 61),
                "RxQuAD": (11, 61),
                "Random": (30, 61),
            },
            "top5": {
                "MALMR": (15, 55),
                "MMR": (5, 55),
                "xQuAD": (6, 55),
                "RxQuAD": (6, 55),
                "Random": (17, 55),
            },
        },
    },
    "leastpop_interactions_10pct": {
        "ItemKNN": {
            "top10": {
                "MALMR": (10, 27),
                "MMR": (7, 27),
                "xQuAD": (10, 27),
                "RxQuAD": (12, 27),
                "Random": (15, 27),
            },
            "top5": {
                "MALMR": (6, 21),
                "MMR": (1, 21),
                "xQuAD": (2, 21),
                "RxQuAD": (4, 21),
                "Random": (7, 21),
            },
        },
        "UserKNN": {
            "top10": {
                "MALMR": (32, 58),
                "MMR": (19, 58),
                "xQuAD": (21, 58),
                "RxQuAD": (22, 58),
                "Random": (33, 58),
            },
            "top5": {
                "MALMR": (15, 55),
                "MMR": (5, 55),
                "xQuAD": (6, 55),
                "RxQuAD": (6, 55),
                "Random": (17, 55),
            },
        },
    },
    "leastpop_recommendations": {
        "ItemKNN": {
            "top10": {
                "MALMR": (88, 196),
                "MMR": (84, 196),
                "xQuAD": (61, 196),
                "RxQuAD": (64, 196),
                "Random": (88, 196),
            },
            "top5": {
                "MALMR": (41, 167),
                "MMR": (36, 167),
                "xQuAD": (21, 167),
                "RxQuAD": (19, 167),
                "Random": (48, 167),
            },
        },
        "UserKNN": {
            "top10": {
                "MALMR": (86, 189),
                "MMR": (94, 189),
                "xQuAD": (57, 189),
                "RxQuAD": (60, 189),
                "Random": (102, 189),
            },
            "top5": {
                "MALMR": (38, 166),
                "MMR": (36, 166),
                "xQuAD": (18, 166),
                "RxQuAD": (15, 166),
                "Random": (59, 166),
            },
        },
    },
}

# =========================================================
# HELPERS
# =========================================================
def normalize_exposure(count, upper_bound):
    return count / upper_bound if upper_bound else 0.0

def pareto_front(points):
    """
    points: list of tuples (label, x, y)
    Maximization on both x and y.
    """
    frontier = []
    for i, (label_i, x_i, y_i) in enumerate(points):
        dominated = False
        for j, (label_j, x_j, y_j) in enumerate(points):
            if i == j:
                continue
            if (x_j >= x_i and y_j >= y_i) and (x_j > x_i or y_j > y_i):
                dominated = True
                break
        if not dominated:
            frontier.append((label_i, x_i, y_i))
    return sorted(frontier, key=lambda t: t[1])

def scenario_title(scenario):
    return {
        "quartiles": "quartiles",
        "leastpop_interactions_10pct": "least-pop interactions (10%)",
        "leastpop_recommendations": "least-pop recommendations",
    }[scenario]

def cutoff_label(cutoff):
    return "top10" if cutoff == "top10" else "top5"

def y_axis_label(cutoff):
    return "LPE@10" if cutoff == "top10" else "LPE@5"

def scenario_title(scenario):
    return {
        "quartiles": "Quartiles",
        "leastpop_interactions_10pct": "Least-Popular Interactions (10%)",
        "leastpop_recommendations": "Least-Popular Recommendations",
    }[scenario]

def cutoff_title(cutoff):
    return {
        "top10": "Top-10",
        "top5": "Top-5",
    }[cutoff]

# =========================================================
# PLOT FUNCTION
# =========================================================
def plot_pareto(scenario, backbone, cutoff):
    points = []

    for method in METHODS:
        x = ndcg_data[scenario][backbone][method]
        count, ub = exposure_data[scenario][backbone][cutoff][method]
        y = normalize_exposure(count, ub)
        points.append((method, x, y))

    frontier = pareto_front(points)
    frontier_names = {p[0] for p in frontier}

    fig, ax = plt.subplots(figsize=(7, 5))

    # transparent background
    ax.set_facecolor("none")
    fig.patch.set_alpha(0)

    # plot points
    for method, x, y in points:
        marker = MARKERS[method]
        short_label = LABELS[method]
        color = POWDER_BLUE if method in frontier_names else ICE_BLUE

        if method == "MALMR":
            ax.scatter(
                x, y,
                marker=marker,
                s=MALMR_MARKER_SIZE,
                c=color,
                linewidths=0.5,
                edgecolors=DEEP_BLUE,
                zorder=3                
            )
        else:
            ax.scatter(
                x, y,
                marker=marker,
                s=MARKER_SIZE,
                c=color,
                linewidths=0.5,
                edgecolors=DEEP_BLUE,
                zorder=3
            )

        ax.annotate(
            short_label,
            (x, y),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=LABEL_SIZE
        )

    # draw frontier
    fx = [p[1] for p in frontier]
    fy = [p[2] for p in frontier]
    ax.plot(
        fx, fy,
        linestyle="-",
        linewidth=2,
        color=DEEP_BLUE,
        zorder=2
    )

    # title and labels
    title = f"{backbone} — {scenario_title(scenario)} — {cutoff_title(cutoff)}"
    # ax.set_title(title, fontsize=TITLE_SIZE)
    ax.set_xlabel("NDCG@10", fontsize=AXIS_SIZE)
    ax.set_ylabel(y_axis_label(cutoff), fontsize=AXIS_SIZE)

    # light grid
    ax.grid(True, alpha=0.25, linewidth=0.5)

    # automatic scales with margins
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]

    x_margin = (max(xs) - min(xs)) * 0.10 if max(xs) != min(xs) else 0.001
    y_margin = (max(ys) - min(ys)) * 0.15 if max(ys) != min(ys) else 0.01

    ax.set_xlim(min(xs) - x_margin, max(xs) + x_margin)
    ax.set_ylim(max(0, min(ys) - y_margin), max(ys) + y_margin)

    ax.tick_params(axis="both", labelsize=TICK_SIZE)

    fig.tight_layout()

    # save both png and pdf
    base_name = f"{scenario}_{backbone}_{cutoff}"
    out_path = OUTDIR / f"pareto_{base_name}.pdf"
    fig.savefig(out_path, bbox_inches="tight", transparent=True)
    plt.close(fig)

# =========================================================
# GENERATE ALL 12 PLOTS
# =========================================================
jobs = [
    ("quartiles", "ItemKNN", "top10"),
    ("quartiles", "ItemKNN", "top5"),
    ("quartiles", "UserKNN", "top10"),
    ("quartiles", "UserKNN", "top5"),
    ("leastpop_interactions_10pct", "ItemKNN", "top10"),
    ("leastpop_interactions_10pct", "ItemKNN", "top5"),
    ("leastpop_interactions_10pct", "UserKNN", "top10"),
    ("leastpop_interactions_10pct", "UserKNN", "top5"),
    ("leastpop_recommendations", "ItemKNN", "top10"),
    ("leastpop_recommendations", "ItemKNN", "top5"),
    ("leastpop_recommendations", "UserKNN", "top10"),
    ("leastpop_recommendations", "UserKNN", "top5"),
]

for scenario, backbone, cutoff in jobs:
    plot_pareto(scenario, backbone, cutoff)

print(f"Done. Plots saved in: {OUTDIR}")
