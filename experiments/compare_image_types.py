"""Which prior works on which type of image? (ECE 771 project)

Runs the deblurring methods of compare_methods.py on every image in
datasets/image_types/<category>/ (built by prepare_image_types.py; add your own
images to any category folder) and compares them by category. Every image is
grayscale and 256 x 256, blurred with a Levin et al. motion kernel plus Gaussian
noise, as in the deepinv example.

For each image it also fits a generalized Gaussian to the image's own pixel
differences. Its shape p says which prior the image's statistics match: p = 2 is
Gaussian (Tikhonov), p = 1 Laplace (total variation), p < 1 heavier tails
(hyper-Laplacian).

Results are cached per image, so an interrupted run resumes where it stopped.

Run from the repository root in the DL conda environment:
    python -m experiments.prepare_image_types          # once: build the image set
    python -m experiments.compare_image_types --list   # show the images and the plan; computes nothing
    python -m experiments.compare_image_types          # run everything
    python -m experiments.compare_image_types --quick  # smaller parameter grids, about half the time
    python -m experiments.compare_image_types --report # rebuild tables and figures from cached results
    python -m experiments.compare_image_types --refine-edges  # re-tune cached results whose best
                                                  # parameter sat at the end of its grid
Results are written to ./results/image_types.
"""

import argparse
import csv
import json
import math
import textwrap
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import deepinv as dinv
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.optimize import brentq
from deepinv.utils.demo import load_degradation

from experiments.compare_methods import LABELS, LAMBDAS, METHODS, PNP_STRENGTHS, WAVELET_LAMBDAS, plot_crops, run_methods
from experiments.prepare_image_types import CATEGORIES, OUT_DIR as IMAGE_DIR, SIZE, load_gray_square
from deblur.paths import DEG_DIR, RESULTS_DIR
from deblur.plotting import INK, INK_2, MUTED, style_axes
from deblur.priors import psnr

OUT_DIR = RESULTS_DIR / "image_types"
CACHE_DIR = OUT_DIR / "cache"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
QUICK_GRIDS = {"lambdas": np.geomspace(1e-3, 1e-1, 7), "wavelet_lambdas": np.geomspace(2e-3, 2e-2, 4),
               "pnp_strengths": [0.1, 0.2, 0.4]}
FULL_GRIDS = {"lambdas": LAMBDAS, "wavelet_lambdas": WAVELET_LAMBDAS, "pnp_strengths": PNP_STRENGTHS}
SECONDS_PER_IMAGE = {"full": 75, "quick": 40}  # rough estimates for one grayscale image on a CPU

# One categorical color (slots 1-7) and marker per category; extra user folders get gray.
CATEGORY_STYLE = {
    "piecewise_constant": ("#2a78d6", "o"),
    "text": ("#eb6834", "s"),
    "natural": ("#1baf7a", "^"),
    "texture": ("#eda100", "D"),
    "smooth": ("#e87ba4", "v"),
    "medical": ("#008300", "P"),
    "astronomy": ("#6250d6", "X"),
}
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SHORT_LABELS = {"piecewise_constant": "Piecewise", "text": "Text", "natural": "Natural", "texture": "Texture",
                "smooth": "Smooth", "medical": "Medical", "astronomy": "Astro."}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show the images and the plan, then stop")
    parser.add_argument("--report", action="store_true", help="only rebuild tables and figures from the cache")
    parser.add_argument("--quick", action="store_true", help="smaller parameter grids")
    parser.add_argument("--categories", default=None, help="comma-separated category folders to run")
    parser.add_argument("--methods", default=None,
                        help="comma-separated method keys to run: " + ", ".join(LABELS))
    parser.add_argument("--overwrite", action="store_true", help="recompute images that are already cached")
    parser.add_argument("--refine-edges", action="store_true",
                        help="re-tune cached methods whose best parameter was at the end of its grid")
    parser.add_argument("--kernel-index", type=int, default=1, help="Levin et al. motion kernel, 0-7")
    parser.add_argument("--noise", type=float, default=0.05, help="Gaussian noise standard deviation")
    args = parser.parse_args()
    if args.methods:
        args.methods = [m.strip() for m in args.methods.split(",")]
        unknown = set(args.methods) - set(LABELS)
        if unknown:
            parser.error(f"unknown method keys {sorted(unknown)}; choose from {', '.join(LABELS)}")
    return args


def category_label(category):
    return CATEGORIES.get(category, category.replace("_", " ").capitalize())


def find_images(only=None):
    """[(category, name, path)] for every image under IMAGE_DIR; known categories first, in report order."""
    if not IMAGE_DIR.exists():
        return []
    folders = {p.name: p for p in IMAGE_DIR.iterdir() if p.is_dir()}
    order = [c for c in CATEGORIES if c in folders] + sorted(set(folders) - set(CATEGORIES))
    if only:
        order = [c for c in order if c in only]
    return [(category, path.stem, path)
            for category in order
            for path in sorted(folders[category].iterdir()) if path.suffix.lower() in IMAGE_SUFFIXES]


def gradient_shape(x):
    """Shape p of a generalized Gaussian fitted to the pixel differences of x, by moment matching.

    For a generalized Gaussian, (E|g|)^2 / E[g^2] = Gamma(2/p)^2 / (Gamma(1/p) Gamma(3/p)),
    which rises with p: p = 2 is Gaussian, p = 1 Laplace, p < 1 heavier-tailed.
    """
    g = torch.cat([(x[..., :, 1:] - x[..., :, :-1]).flatten(), (x[..., 1:, :] - x[..., :-1, :]).flatten()]).double()
    second = (g**2).mean().item()
    if second == 0:
        return float("nan")
    ratio = g.abs().mean().item() ** 2 / second

    def gap(p):
        return math.exp(2 * math.lgamma(2 / p) - math.lgamma(1 / p) - math.lgamma(3 / p)) - ratio

    low, high = 0.05, 10.0
    if gap(low) >= 0:
        return low
    if gap(high) <= 0:
        return high
    return brentq(gap, low, high)


def save_gray(path, image):
    plt.imsave(path, image[0, 0].clamp(0, 1).cpu().numpy(), cmap="gray", vmin=0, vmax=1)


def print_plan(images, args):
    print(f"Images in {IMAGE_DIR}:")
    for category in dict.fromkeys(c for c, _, _ in images):
        names = [n for c, n, _ in images if c == category]
        print(f"  {category_label(category):30s} {len(names):2d}  {', '.join(names)}")
    methods = args.methods or list(LABELS)
    mode = "quick" if args.quick else "full"
    cached = sum((CACHE_DIR / f"{c}__{n}.json").exists() for c, n, _ in images)
    todo = len(images) if args.overwrite else len(images) - cached
    print(f"\n{len(images)} images x {len(methods)} methods ({', '.join(methods)}), {mode} parameter grids,")
    print(f"Levin kernel {args.kernel_index}, noise sigma {args.noise}. {cached} images already cached.")
    print(f"Rough time for the remaining {todo} images: about {todo * SECONDS_PER_IMAGE[mode] / 60:.0f} min "
          "(an estimate; actual time depends on the computer).")


def setup(images, args):
    """Blur kernel, physics, all images as one (N, 1, H, W) tensor, and the SSIM metric."""
    device = dinv.utils.get_device()
    kernel = load_degradation("Levin09.npy", DEG_DIR / "kernels", index=args.kernel_index).unsqueeze(0).unsqueeze(0)
    physics = dinv.physics.BlurFFT(img_size=(1, SIZE, SIZE), filter=kernel, device=device,
                                   noise_model=dinv.physics.GaussianNoise(sigma=args.noise))
    stack = torch.stack([torch.from_numpy(load_gray_square(path))[None] for _, _, path in images]).to(device)
    return kernel, physics, stack, dinv.metric.SSIM()


def refine_edges(images, args, settings):
    """Re-tune, with self-extending grids, cached methods whose best parameter ended at a grid edge.

    Only those methods are re-run, on the same noisy image; returns the records of all cached images.
    """
    kernel, physics, stack, ssim = setup(images, args)
    grids = QUICK_GRIDS if args.quick else FULL_GRIDS
    records = []
    for index, (category, name, _) in enumerate(images):
        cache = CACHE_DIR / f"{category}__{name}.json"
        if not cache.exists():
            continue
        record = json.loads(cache.read_text(encoding="utf-8"))
        keys = [k for k, m in record["methods"].items() if "grid edge" in m["parameter"]]
        if keys and record["settings"] == settings:
            x = stack[index : index + 1]
            torch.manual_seed(0)
            y = physics(x)
            train = torch.cat([stack[:index], stack[index + 1 :]])
            results = run_methods(x, y, physics, kernel, train, args.noise, methods=keys, **grids)
            for key in keys:
                x_hat, parameter, seconds = results[key]
                old = record["methods"][key]
                record["methods"][key] = {"psnr": psnr(x_hat, x).item(), "ssim": ssim(x_hat.clamp(0, 1), x).item(),
                                          "parameter": parameter, "time": seconds}
                save_gray(OUT_DIR / category / name / f"{key}.png", x_hat)
                print(f"{name}: {LABELS[key]}, {old['parameter']} -> {parameter}, "
                      f"PSNR {old['psnr']:.2f} -> {record['methods'][key]['psnr']:.2f} dB", flush=True)
            cache.write_text(json.dumps(record, indent=1), encoding="utf-8")
        records.append(record)
    return records


def run_image(category, name, x, physics, kernel, train, args, settings, ssim):
    """Run the methods on one image, save its reconstructions, and return its record."""
    torch.manual_seed(0)
    y = physics(x)
    grids = QUICK_GRIDS if args.quick else FULL_GRIDS
    results = run_methods(x, y, physics, kernel, train, args.noise, methods=args.methods, **grids)

    folder = OUT_DIR / category / name
    folder.mkdir(parents=True, exist_ok=True)
    save_gray(folder / "ground_truth.png", x)
    save_gray(folder / "blurred_input.png", y)
    record = {"category": category, "image": name, "settings": settings, "gradient_shape": gradient_shape(x),
              "input_psnr": psnr(y, x).item(), "input_ssim": ssim(y.clamp(0, 1), x).item(), "methods": {}}
    for key, _, _ in METHODS:
        if key in results:
            x_hat, parameter, seconds = results[key]
            save_gray(folder / f"{key}.png", x_hat)
            record["methods"][key] = {"psnr": psnr(x_hat, x).item(), "ssim": ssim(x_hat.clamp(0, 1), x).item(),
                                      "parameter": parameter, "time": seconds}
    plot_crops(x, y, results, folder / "crops.png", show=False)
    return record


def summarize(records):
    """{(category, method): mean gain, PSNR and SSIM over the category's images}."""
    summary = {}
    for category in dict.fromkeys(r["category"] for r in records):
        mine = [r for r in records if r["category"] == category]
        for key in LABELS:
            values = [(r["methods"][key], r["input_psnr"]) for r in mine if key in r["methods"]]
            if values:
                summary[(category, key)] = {
                    "gain": float(np.mean([m["psnr"] - inp for m, inp in values])),
                    "psnr": float(np.mean([m["psnr"] for m, _ in values])),
                    "ssim": float(np.mean([m["ssim"] for m, _ in values])),
                    "n": len(values),
                }
    return summary


def plot_heatmap(summary, categories, path):
    """Mean PSNR gain over the blurred input, methods x categories; the best usable method per column is boxed.

    The inverse filter is left out (it is always far below zero), and the oracle Wiener filter is shown
    as a reference but never marked best, since it needs the true image.
    """
    keys = [k for k, _, _ in METHODS if k != "inverse" and any((c, k) in summary for c in categories)]
    data = np.array([[summary[(c, k)]["gain"] if (c, k) in summary else np.nan for c in categories] for k in keys])
    vmin, vmax = max(0.0, float(np.nanmin(data))), float(np.nanmax(data))
    cmap = LinearSegmentedColormap.from_list("ramp", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(2.0 * len(categories) + 3.5, 0.55 * len(keys) + 2.4))
    image = ax.imshow(np.clip(data, vmin, vmax), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for j in range(len(categories)):
        usable = [i for i, k in enumerate(keys) if k != "wiener_oracle" and not np.isnan(data[i, j])]
        best = max(usable, key=lambda i: data[i, j]) if usable else None
        for i in range(len(keys)):
            if np.isnan(data[i, j]):
                continue
            dark = (min(max(data[i, j], vmin), vmax) - vmin) / max(vmax - vmin, 1e-9) > 0.55
            ax.text(j, i, f"{data[i, j]:.1f}" + (" best" if i == best else ""), ha="center", va="center",
                    fontsize=9, color="white" if dark else INK, fontweight="bold" if i == best else "normal")
        if best is not None:
            ax.add_patch(Rectangle((j - 0.5, best - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2))
    n_images = {c: max(summary[(c, k)]["n"] for k in keys if (c, k) in summary) for c in categories}
    ax.set_xticks(range(len(categories)),
                  [textwrap.fill(category_label(c), 14) + f"\n({n_images[c]})" for c in categories],
                  fontsize=9, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(keys)), [LABELS[k] for k in keys], fontsize=10, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("Mean PSNR gain over the blurred input (dB)", color=INK_2)
    bar.ax.tick_params(colors=INK_2)
    ax.set_title("Which method works best on which type of image (number of images in brackets)",
                 color=INK, loc="left", pad=40)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_shape_scatter(records, path):
    """Gradient shape p of each image against how much total variation beats Tikhonov on it."""
    points = [r for r in records if "tv" in r["methods"] and "tikhonov" in r["methods"]
              and not math.isnan(r["gradient_shape"])]
    if not points:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for category in dict.fromkeys(r["category"] for r in points):
        color, marker = CATEGORY_STYLE.get(category, (MUTED, "*"))
        mine = [r for r in points if r["category"] == category]
        ax.scatter([r["gradient_shape"] for r in mine],
                   [r["methods"]["tv"]["psnr"] - r["methods"]["tikhonov"]["psnr"] for r in mine],
                   color=color, marker=marker, s=70, edgecolor="white", linewidth=1, label=category_label(category),
                   zorder=3)
    ax.axhline(0, color=MUTED, linewidth=1)
    for p, text in [(1, "Laplace: TV's prior"), (2, "Gaussian: Tikhonov's prior")]:
        ax.axvline(p, color=MUTED, linestyle="--", linewidth=1)
        ax.text(p, 1.01, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
                color=INK_2)
    ax.set_xlabel("Shape p of the image's gradient distribution (generalized Gaussian fit)", color=INK)
    ax.set_ylabel("PSNR of total variation minus Tikhonov (dB)", color=INK)
    ax.set_title("Does the prior that matches the image's statistics win?", color=INK, loc="left", pad=22)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_latex_table(summary, records, categories, path):
    """LaTeX table of mean PSNR gain per method and category, with the best usable method per column in bold."""
    keys = [k for k, _, _ in METHODS if any((c, k) in summary for c in categories)]
    best = {}
    for c in categories:
        usable = [(summary[(c, k)]["gain"], k) for k in keys
                  if (c, k) in summary and k not in ("wiener_oracle", "inverse")]
        best[c] = max(usable)[1] if usable else None

    def number(value):
        return f"{value:.2f}".replace("-", "$-$")

    def label(key):
        return LABELS[key].replace("–", "--").replace("ℓ1", r"$\ell_1$")

    counts = [str(sum(r["category"] == c for r in records)) for c in categories]
    shapes = [f"{np.nanmean([r['gradient_shape'] for r in records if r['category'] == c]):.2f}" for c in categories]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(categories) + "@{}}", r"\toprule",
             "Method & " + " & ".join(SHORT_LABELS.get(c, category_label(c)) for c in categories) + r" \\",
             r"Images & " + " & ".join(counts) + r" \\",
             r"Gradient shape $\hat p$ & " + " & ".join(shapes) + r" \\", r"\midrule"]
    for k in keys:
        cells = []
        for c in categories:
            if (c, k) not in summary:
                cells.append("---")
            elif best[c] == k:
                cells.append(r"\textbf{" + number(summary[(c, k)]["gain"]) + "}")
            else:
                cells.append(number(summary[(c, k)]["gain"]))
        lines.append(label(k) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report(records):
    if not records:
        print("No results to report yet.")
        return
    categories = list(dict.fromkeys(r["category"] for r in records))
    with open(OUT_DIR / "results_per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "image", "gradient_shape_p", "method", "parameter", "psnr", "ssim",
                         "gain_over_input", "time_s"])
        for r in records:
            writer.writerow([r["category"], r["image"], f"{r['gradient_shape']:.3f}", "Blurred input", "",
                             f"{r['input_psnr']:.4f}", f"{r['input_ssim']:.4f}", "0", ""])
            for key, m in r["methods"].items():
                writer.writerow([r["category"], r["image"], f"{r['gradient_shape']:.3f}", LABELS[key],
                                 m["parameter"], f"{m['psnr']:.4f}", f"{m['ssim']:.4f}",
                                 f"{m['psnr'] - r['input_psnr']:.4f}", f"{m['time']:.3f}"])

    summary = summarize(records)
    with open(OUT_DIR / "summary_by_category.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "method", "images", "mean_gain_db", "mean_psnr", "mean_ssim"])
        for (category, key), s in summary.items():
            writer.writerow([category_label(category), LABELS[key], s["n"], f"{s['gain']:.4f}",
                             f"{s['psnr']:.4f}", f"{s['ssim']:.4f}"])

    print("\nBest usable method per image type (mean PSNR gain over the blurred input):")
    with open(OUT_DIR / "winners_by_category.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "images", "mean_gradient_shape_p", "best", "best_gain_db", "runner_up",
                         "runner_up_gain_db", "oracle_wiener_gain_db"])
        for category in categories:
            ranked = sorted(((s["gain"], key) for (c, key), s in summary.items()
                             if c == category and key not in ("wiener_oracle", "inverse")), reverse=True)
            if not ranked:
                continue
            shapes = [r["gradient_shape"] for r in records if r["category"] == category]
            oracle = summary.get((category, "wiener_oracle"), {}).get("gain", float("nan"))
            second = ranked[1] if len(ranked) > 1 else (float("nan"), None)
            writer.writerow([category_label(category), len(shapes), f"{np.nanmean(shapes):.3f}", LABELS[ranked[0][1]],
                             f"{ranked[0][0]:.4f}", LABELS.get(second[1], ""), f"{second[0]:.4f}", f"{oracle:.4f}"])
            print(f"  {category_label(category):30s} p = {np.nanmean(shapes):4.2f}  best {LABELS[ranked[0][1]]} "
                  f"(+{ranked[0][0]:.2f} dB), then {LABELS.get(second[1], '-')} (+{second[0]:.2f} dB)")

    edges = [(r["image"], LABELS[k], m["parameter"]) for r in records for k, m in r["methods"].items()
             if "grid edge" in m["parameter"] or "limit reached" in m["parameter"]]
    if edges:
        print("\nParameters at the end of their search grid (a wider grid might do better):")
        for image, method, parameter in edges:
            print(f"  {image}: {method}, {parameter}")

    plot_heatmap(summary, categories, OUT_DIR / "heatmap_by_category.png")
    plot_shape_scatter(records, OUT_DIR / "gradient_shape_vs_tv_gain.png")
    write_latex_table(summary, records, categories, OUT_DIR / "summary_table.tex")
    print(f"\nSaved tables and figures to {OUT_DIR}")


def main():
    args = parse_args()
    only = set(args.categories.split(",")) if args.categories else None
    images = find_images(only)
    if not images:
        print(f"No images found in {IMAGE_DIR}. Run python -m experiments.prepare_image_types first.")
        return
    if args.list:
        print_plan(images, args)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)
    settings = {"kernel_index": args.kernel_index, "noise": args.noise, "quick": args.quick,
                "methods": sorted(args.methods or LABELS)}
    records = []
    if args.report:
        for category, name, _ in images:
            cache = CACHE_DIR / f"{category}__{name}.json"
            if cache.exists():
                records.append(json.loads(cache.read_text(encoding="utf-8")))
        build_report(records)
        return
    if args.refine_edges:
        build_report(refine_edges(images, args, settings))
        return

    kernel, physics, stack, ssim = setup(images, args)
    for index, (category, name, _) in enumerate(images):
        cache = CACHE_DIR / f"{category}__{name}.json"
        if cache.exists() and not args.overwrite:
            record = json.loads(cache.read_text(encoding="utf-8"))
            if record["settings"] == settings:
                records.append(record)
                print(f"[{index + 1}/{len(images)}] {name}: cached")
                continue
        print(f"[{index + 1}/{len(images)}] {category_label(category)}: {name} ...", end=" ", flush=True)
        start = time.perf_counter()
        x = stack[index : index + 1]
        train = torch.cat([stack[:index], stack[index + 1 :]])  # Wiener spectrum from every other image
        record = run_image(category, name, x, physics, kernel, train, args, settings, ssim)
        cache.write_text(json.dumps(record, indent=1), encoding="utf-8")
        records.append(record)
        print(f"{time.perf_counter() - start:.0f} s", flush=True)

    build_report(records)


if __name__ == "__main__":
    main()
