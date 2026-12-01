"""Add-on: choosing the regularization weight without the ground truth (ECE 771 project).

The other scripts give each MAP prior its best weight lambda, the one with the highest
PSNR against the ground truth (the oracle). A real user has no ground truth, so this
script tests two rules that use only the data y, the blur K and the noise level sigma:

  * discrepancy principle: the lambda at which ||K x_lam - y||^2 = n sigma^2;
  * Monte-Carlo SURE: the lambda that minimizes Stein's unbiased estimate of the
    prediction risk ||K (x_lam - x)||^2.

Both are applied to the five MAP priors (Tikhonov, Huber, total variation,
hyper-Laplacian, wavelet l1) on the three Set3C images, with the blur and noise of
compare_methods.py, and compared with the oracle. The other scripts and their
results are not changed.

Run from the repository root in the DL conda environment:
    python -m experiments.compare_lambda_selection            # about 25 minutes on a CPU
    python -m experiments.compare_lambda_selection --quick    # every other lambda, about half the time
    python -m experiments.compare_lambda_selection --images butterfly --priors tv huber
    python -m experiments.compare_lambda_selection --report   # redraw tables and figures from the cache
Finished (image, prior) pairs are cached, so an interrupted run resumes where it stopped.
Outputs go to results/lambda_selection/.
"""

import argparse
import csv
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import deepinv as dinv
from torchvision import transforms
from deepinv.utils.demo import load_dataset, load_degradation

from deblur import lambda_selection as ls
from deblur import methods as mm
from deblur.paths import DATA_DIR, DEG_DIR, RESULTS_DIR
from deblur.plotting import INK, INK_2, MUTED, style_axes
from deblur.priors import admm_deblur, make_penalties, psnr

OUT_DIR = RESULTS_DIR / "lambda_selection"
CACHE_DIR = OUT_DIR / "cache"

# The grids of compare_methods.py (same spacing), extended upward so that the discrepancy
# principle, which picks larger weights than the oracle, still lands inside them.
LAMBDAS = np.geomspace(1e-3, 10**-0.5, 16)
WAVELET_LAMBDAS = 2e-3 * 10 ** (np.arange(10) / 7)

PRIORS = {  # key -> label
    "tikhonov": "Tikhonov",
    "huber": "Huber",
    "tv": "Total variation",
    "hyper_laplacian": "Hyper-Laplacian",
    "wavelet": "Wavelet ℓ1 (Haar)",
}
LATEX_LABELS = {"wavelet": r"Wavelet $\ell_1$ (Haar)"}
RULES = {  # key -> (label, color)
    "oracle": ("Oracle (needs the ground truth)", INK),
    "disc": ("Discrepancy principle", "#2a78d6"),
    "sure": ("Monte-Carlo SURE", "#eb6834"),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", nargs="+", help="Set3C image names (default: all three)")
    parser.add_argument("--priors", nargs="+", choices=list(PRIORS), help="priors (default: all five)")
    parser.add_argument("--quick", action="store_true", help="use every other lambda of the grids")
    parser.add_argument("--report", action="store_true", help="only redraw tables and figures from the cache")
    parser.add_argument("--overwrite", action="store_true", help="recompute cached pairs")
    parser.add_argument("--eps", type=float, default=1e-3, help="size of the SURE probe perturbation")
    parser.add_argument("--noise", type=float, default=0.05, help="Gaussian noise level sigma")
    parser.add_argument("--kernel-index", type=int, default=1, help="Levin et al. motion kernel, 0-7")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--show", action="store_true", help="open the figures")
    return parser.parse_args()


def make_solver(key, physics, penalties):
    if key == "wavelet":
        return lambda data, lam: mm.admm_wavelet_l1(data, physics, lam)[0]
    penalty = penalties[key]
    return lambda data, lam: admm_deblur(data, physics, penalty, lam)[0]


def evaluate(key, x, y, physics, penalties, sigma, lambdas, eps):
    """Sweep lambda for one prior and image, apply the two rules, and solve once at each choice."""
    H = mm.blur_transfer(physics, y)
    solve = make_solver(key, physics, penalties)
    start = time.perf_counter()
    rows = ls.sweep(y, H, solve, lambdas, sigma, eps=eps, x_gt=x)
    target = y.numel() * sigma**2

    result = {"sweep": [{k: r[k] for k in ("lambda", "residual", "sure", "psnr", "risk")} for r in rows],
              "target": target, "solves": 2 * len(rows)}
    lam, edge = ls.oracle_lambda(rows)
    result["oracle"] = {"lambda": lam, "psnr": max(r["psnr"] for r in rows), "at_edge": edge}
    for rule, (lam, edge) in (("disc", ls.discrepancy_lambda(rows, target)), ("sure", ls.sure_lambda(rows))):
        on_grid = [r for r in rows if np.isclose(r["lambda"], lam, rtol=1e-9)]
        if on_grid:
            value = on_grid[0]["psnr"]
        else:
            value = psnr(solve(y, lam), x).item()
            result["solves"] += 1
        result[rule] = {"lambda": lam, "psnr": value, "at_edge": edge}
    result["seconds"] = time.perf_counter() - start
    return result


def load_set3c(args):
    transform = transforms.Compose([transforms.CenterCrop(args.img_size), transforms.ToTensor()])
    kernel = load_degradation("Levin09.npy", DEG_DIR / "kernels", index=args.kernel_index)
    kernel = kernel.unsqueeze(0).unsqueeze(0)
    dataset = load_dataset("set3c", transform=transform, data_dir=DATA_DIR)
    names = sorted(p.stem for p in (DATA_DIR / "set3c" / "0").glob("*.png"))  # ImageFolder order
    device = dinv.utils.get_device()
    physics = dinv.physics.BlurFFT(
        img_size=(3, args.img_size, args.img_size),
        filter=kernel,
        device=device,
        noise_model=dinv.physics.GaussianNoise(sigma=args.noise),
    )
    return dataset, names, physics, device


def run(args):
    dataset, names, physics, device = load_set3c(args)
    penalties = make_penalties(0.02, 2 / 3)
    images = args.images or names
    priors = args.priors or list(PRIORS)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name in images:
        x = dataset[names.index(name)].unsqueeze(0).to(device)
        torch.manual_seed(0)  # the same noise as compare_methods.py
        y = physics(x)
        for key in priors:
            path = CACHE_DIR / f"{name}_{key}.json"
            if path.exists() and not args.overwrite:
                print(f"{name:10s} {PRIORS[key]:18s} cached", flush=True)
                continue
            grid = WAVELET_LAMBDAS if key == "wavelet" else LAMBDAS
            if args.quick:
                grid = grid[::2]
            result = evaluate(key, x, y, physics, penalties, args.noise, grid, args.eps)
            result.update(image=name, prior=key, eps=args.eps, quick=args.quick)
            path.write_text(json.dumps(result, indent=1))
            print(f"{name:10s} {PRIORS[key]:18s} oracle {result['oracle']['psnr']:6.2f}  "
                  f"discrepancy {result['disc']['psnr']:6.2f}  SURE {result['sure']['psnr']:6.2f} dB  "
                  f"({result['solves']} solves, {result['seconds']:.0f} s)", flush=True)


def load_cache():
    results = {}
    for path in sorted(CACHE_DIR.glob("*.json")):
        result = json.loads(path.read_text())
        results[(result["image"], result["prior"])] = result
    return results


def write_tables(results, images, priors):
    with open(OUT_DIR / "lambda_selection.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "prior"] + [f"{rule}_{field}" for rule in RULES for field in ("lambda", "psnr")]
                        + ["disc_loss", "sure_loss", "edge_flags", "solves", "seconds"])
        for name in images:
            for key in priors:
                r = results[(name, key)]
                edges = ";".join(rule for rule in RULES if r[rule]["at_edge"])
                writer.writerow([name, PRIORS[key]]
                                + [f"{r[rule][field]:.4g}" for rule in RULES for field in ("lambda", "psnr")]
                                + [f"{r['oracle']['psnr'] - r[rule]['psnr']:.3f}" for rule in ("disc", "sure")]
                                + [edges, r["solves"], f"{r['seconds']:.0f}"])

    summary = []
    for key in priors:
        mine = [results[(name, key)] for name in images]
        row = {"prior": key}
        for rule in RULES:
            row[f"{rule}_psnr"] = float(np.mean([r[rule]["psnr"] for r in mine]))
        for rule in ("disc", "sure"):
            losses = [r["oracle"]["psnr"] - r[rule]["psnr"] for r in mine]
            row[f"{rule}_loss"], row[f"{rule}_worst"] = float(np.mean(losses)), float(np.max(losses))
        summary.append(row)

    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prior", "oracle_psnr", "disc_psnr", "disc_mean_loss", "disc_worst_loss",
                         "sure_psnr", "sure_mean_loss", "sure_worst_loss"])
        for row in summary:
            writer.writerow([PRIORS[row["prior"]]] + [f"{row[k]:.3f}" for k in (
                "oracle_psnr", "disc_psnr", "disc_loss", "disc_worst", "sure_psnr", "sure_loss", "sure_worst")])

    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r" & Oracle & \multicolumn{2}{c}{Discrepancy} & \multicolumn{2}{c}{SURE} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Prior & PSNR & PSNR & Loss & PSNR & Loss \\", r"\midrule"]
    def fmt(value):
        text = f"{value:.2f}"
        return "0.00" if text == "-0.00" else text.replace("-", "$-$")

    for row in summary:
        label = LATEX_LABELS.get(row["prior"], PRIORS[row["prior"]])
        cells = [row[k] for k in ("oracle_psnr", "disc_psnr", "disc_loss", "sure_psnr", "sure_loss")]
        lines.append(f"{label} & " + " & ".join(fmt(v) for v in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    (OUT_DIR / "lambda_table.tex").write_text("\n".join(lines), encoding="utf-8")
    return summary


LINESTYLE = {"oracle": ":", "disc": "-", "sure": "-"}


def mark_choices(ax, result, rules):
    """Vertical lines at the lambda each rule chose."""
    for rule in rules:
        ax.axvline(result[rule]["lambda"], color=RULES[rule][1], linewidth=1.5, linestyle=LINESTYLE[rule])


def plot_sweeps(results, name, priors, path, show):
    """One row per prior: PSNR, SURE against the true prediction risk, and residual against the target."""
    fig, axes = plt.subplots(len(priors), 3, figsize=(12, 2.9 * len(priors)), squeeze=False)
    for row, key in enumerate(priors):
        r = results[(name, key)]
        lam = np.array([s["lambda"] for s in r["sweep"]])
        ax = axes[row, 0]
        ax.plot(lam, [s["psnr"] for s in r["sweep"]], color=INK_2, marker="o", markersize=3.5, linewidth=1.4)
        mark_choices(ax, r, RULES)
        ax.set_ylabel(f"{PRIORS[key]}\nPSNR (dB)", color=INK)

        ax = axes[row, 1]
        ax.plot(lam, [s["risk"] for s in r["sweep"]], color=INK, linestyle="--", linewidth=1.4, zorder=3,
                label="True prediction risk")
        ax.plot(lam, [s["sure"] for s in r["sweep"]], color=RULES["sure"][1], marker="o", markersize=3.5,
                linewidth=1.4, label="SURE (no ground truth)")
        ax.set_yscale("log")
        mark_choices(ax, r, ["sure"])
        ax.set_ylabel(r"$\|K(\hat{x}_\lambda - x)\|^2$", color=INK)

        ax = axes[row, 2]
        ax.plot(lam, [s["residual"] / r["target"] for s in r["sweep"]], color=INK_2, marker="o",
                markersize=3.5, linewidth=1.4)
        ax.axhline(1, color=MUTED, linewidth=1)
        mark_choices(ax, r, ["disc"])
        ax.set_ylabel(r"$\|K\hat{x}_\lambda - y\|^2 / N\sigma^2$", color=INK)
        for ax in axes[row]:
            ax.set_xscale("log")
            style_axes(ax)
    for ax, title in zip(axes[0], ["PSNR against λ", "SURE tracks the true risk", "Discrepancy: residual = noise"]):
        ax.set_title(title, color=INK, loc="left", fontsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("λ", color=INK)
    handles = [plt.Line2D([], [], color=color, linewidth=1.5, linestyle=LINESTYLE[rule])
               for rule, (_, color) in RULES.items()]
    handles += [plt.Line2D([], [], color=INK, linestyle="--", linewidth=1.4)]
    labels = [f"λ chosen by: {label}" for label, _ in RULES.values()] + ["True prediction risk (middle column)"]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=10, labelcolor=INK_2,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(f"Choosing λ on {name}", color=INK, x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_loss(results, images, priors, path, show):
    """PSNR lost against the oracle for each rule: bars are the mean, dots the individual images."""
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    width = 0.36
    positions = np.arange(len(priors))
    for offset, rule in ((-width / 2, "disc"), (width / 2, "sure")):
        label, color = RULES[rule]
        losses = np.array([[results[(n, k)]["oracle"]["psnr"] - results[(n, k)][rule]["psnr"] for n in images]
                           for k in priors])
        ax.bar(positions + offset, losses.mean(axis=1), width=width * 0.92, color=color, label=label)
        for i, values in enumerate(losses):
            ax.scatter(np.full(len(values), positions[i] + offset), values, s=14, color=INK, zorder=3,
                       linewidths=0)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(positions, [PRIORS[k] for k in priors], color=INK)
    ax.set_ylabel("PSNR lost against the oracle (dB)", color=INK)
    ax.set_title("Choosing λ without the ground truth: bars are means, dots are images", color=INK, loc="left",
                 fontsize=11)
    style_axes(ax)
    ax.grid(False, axis="x")
    ax.legend(frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def report(args):
    results = load_cache()
    images = [n for n in (args.images or sorted({name for name, _ in results}))
              if all((n, k) in results for k in (args.priors or PRIORS))]
    priors = [k for k in (args.priors or PRIORS) if all((n, k) in results for n in images)]
    if not images or not priors:
        print("Nothing cached yet.")
        return
    summary = write_tables(results, images, priors)
    for name in images:
        plot_sweeps(results, name, priors, OUT_DIR / f"sweep_{name}.png", args.show)
    plot_loss(results, images, priors, OUT_DIR / "loss_vs_oracle.png", args.show)
    pair = [k for k in ("tv", "hyper_laplacian") if k in priors]  # convex vs nonconvex, for the report
    if "butterfly" in images and pair:
        plot_sweeps(results, "butterfly", pair, OUT_DIR / "sweep_butterfly_tv_hyper.png", args.show)

    print(f"\n{'Prior':18s} {'oracle':>7s} {'discrepancy':>18s} {'SURE':>18s}   (mean PSNR, loss)")
    for row in summary:
        print(f"{PRIORS[row['prior']]:18s} {row['oracle_psnr']:7.2f} {row['disc_psnr']:9.2f} "
              f"({row['disc_loss']:5.2f}) {row['sure_psnr']:11.2f} ({row['sure_loss']:5.2f})")
    edges = [(n, k, rule) for n in images for k in priors for rule in RULES if results[(n, k)][rule]["at_edge"]]
    if edges:
        print("At a grid edge (widen the grid):", edges)
    print(f"Outputs in {OUT_DIR}")


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not args.report:
        run(args)
    report(args)


if __name__ == "__main__":
    main()
