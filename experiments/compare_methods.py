"""Compare classical deblurring methods and image priors (ECE 771 project).

Runs every method on the three Set3C images with the deepinv example's setup (a
Levin et al. motion kernel, BlurFFT and Gaussian noise) and reports PSNR, SSIM
and run time.

Methods with a tuning parameter (lambda, the stopping iteration, or the
plug-and-play strength) are tuned per image for the best PSNR, so each number is
that method's best case. The Wiener filter with an estimated spectrum learns the
spectrum from the other two images; the oracle Wiener filter uses the true
image's spectrum and is a reference, not a usable method; unsupervised
Wiener-Hunt sets its own parameters.

Run from the repository root in the DL conda environment:
    conda activate DL
    python -m experiments.compare_methods
Results are written to ./results/methods.
"""

import argparse
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import deepinv as dinv
from torchvision import transforms
from deepinv.utils.demo import load_dataset, load_degradation

from deblur import methods as mm
from deblur.paths import DATA_DIR, DEG_DIR, RESULTS_DIR
from deblur.plotting import INK, INK_2, style_axes, to_image
from deblur.priors import admm_deblur, make_penalties, psnr

OUT_DIR = RESULTS_DIR / "methods"
LAMBDAS = np.geomspace(1e-3, 1e-1, 13)
WAVELET_LAMBDAS = np.geomspace(2e-3, 2e-2, 8)
PNP_STRENGTHS = [0.1, 0.15, 0.2, 0.3, 0.4]

# Family colors are categorical slots 1-5; each family is also named in the legend.
FAMILIES = {
    "Linear (Gaussian prior)": "#2a78d6",
    "ML, stopped early": "#eb6834",
    "Hierarchical Bayes": "#1baf7a",
    "MAP, sparse prior": "#eda100",
    "Plug-and-play": "#e87ba4",
}
METHODS = [  # key, label, family
    ("inverse", "Inverse filter (ML)", "Linear (Gaussian prior)"),
    ("wiener_est", "Wiener, estimated spectrum", "Linear (Gaussian prior)"),
    ("wiener_oracle", "Wiener, oracle spectrum", "Linear (Gaussian prior)"),
    ("tikhonov", "Tikhonov", "Linear (Gaussian prior)"),
    ("landweber", "Landweber", "ML, stopped early"),
    ("richardson_lucy", "Richardson–Lucy", "ML, stopped early"),
    ("wiener_hunt", "Unsupervised Wiener–Hunt", "Hierarchical Bayes"),
    ("huber", "Huber", "MAP, sparse prior"),
    ("tv", "Total variation", "MAP, sparse prior"),
    ("hyper_laplacian", "Hyper-Laplacian", "MAP, sparse prior"),
    ("wavelet", "Wavelet ℓ1 (Haar)", "MAP, sparse prior"),
    ("pnp_nlm", "Plug-and-play (NLM)", "Plug-and-play"),
]
LABELS = {key: label for key, label, _ in METHODS}
FAMILY_OF = {key: family for key, _, family in METHODS}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel-index", type=int, default=1, help="Levin et al. motion kernel, 0-7")
    parser.add_argument("--noise", type=float, default=0.05, help="Gaussian noise standard deviation")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--show", action="store_true", help="show the figures as well as saving them")
    return parser.parse_args()


def best_of(x, grid, run, max_extra=6):
    """Call run(value) -> (x_hat, seconds) for each value in grid; keep the result with the best PSNR.

    If the best value is at either end of the grid, the grid is extended outward with its own spacing,
    up to max_extra more values, for as long as PSNR keeps improving. Also reports whether the final
    choice is still at an end, where a wider search might do better.
    """
    values, scores, results = [], [], []

    def evaluate(value, at_start=False):
        x_hat, seconds = run(value)
        position = 0 if at_start else len(values)
        values.insert(position, value)
        scores.insert(position, psnr(x_hat, x).item())
        results.insert(position, (x_hat, seconds))

    for value in grid:
        evaluate(value)
    for _ in range(max_extra):
        best = int(np.argmax(scores))
        if len(values) < 2 or 0 < best < len(values) - 1:
            break
        if best == len(values) - 1:
            evaluate(values[-1] * values[-1] / values[-2])
        else:
            evaluate(values[0] * values[0] / values[1], at_start=True)
    best = int(np.argmax(scores))
    at_edge = len(values) > 1 and best in (0, len(values) - 1)
    return results[best][0], values[best], results[best][1], at_edge


def run_methods(x, y, physics, kernel, train_images, sigma, methods=None, lambdas=LAMBDAS,
                wavelet_lambdas=WAVELET_LAMBDAS, pnp_strengths=PNP_STRENGTHS):
    """Run methods on one image: {key: (x_hat, parameter description, seconds)}.

    :param methods: keys of the methods to run; default all of METHODS.
    Tuned parameters are chosen for the best PSNR; a choice at the end of its grid is marked
    "(grid edge)" and a stopping iteration at the limit "(limit reached)".
    """
    wanted = set(LABELS) if methods is None else set(methods)
    H = mm.blur_transfer(physics, y)
    penalties = make_penalties()
    results = {}

    def timed(key, function):
        start = time.perf_counter()
        results[key] = (function(), "", time.perf_counter() - start)

    def tuned(key, values, run, describe):
        x_hat, value, seconds, at_edge = best_of(x, values, run)
        results[key] = (x_hat, describe(value) + (" (grid edge)" if at_edge else ""), seconds)

    if "inverse" in wanted:
        timed("inverse", lambda: mm.inverse_filter(y, H))
    if "wiener_est" in wanted:
        timed("wiener_est", lambda: mm.wiener_filter(y, H, mm.radial_power_spectrum(train_images), sigma))
    if "wiener_oracle" in wanted:
        timed("wiener_oracle", lambda: mm.wiener_filter(y, H, torch.fft.fft2(x).abs() ** 2, sigma))

    n_iter = 300
    for key, function in [("landweber", mm.landweber), ("richardson_lucy", mm.richardson_lucy)]:
        if key in wanted:
            x_hat, info = function(y, H, n_iter=n_iter, x_gt=x)
            limit = " (limit reached)" if info["best_iter"] == n_iter else ""
            results[key] = (x_hat, f"stopped at iteration {info['best_iter']}{limit}", info["time"])

    if "wiener_hunt" in wanted:
        timed("wiener_hunt", lambda: mm.unsupervised_wiener_hunt(y, kernel))

    for key in ["tikhonov", "huber", "tv", "hyper_laplacian"]:
        if key in wanted:
            def run(lam, penalty=penalties[key]):
                x_hat, metrics = admm_deblur(y, physics, penalty, float(lam))
                return x_hat, metrics["time"]
            tuned(key, lambdas, run, lambda lam: f"λ = {lam:.1e}")

    if "wavelet" in wanted:
        def run_wavelet(lam):
            x_hat, metrics = mm.admm_wavelet_l1(y, physics, float(lam))
            return x_hat, metrics["time"]
        tuned("wavelet", wavelet_lambdas, run_wavelet, lambda lam: f"λ = {lam:.1e}")

    if "pnp_nlm" in wanted:
        def run_pnp(strength):
            x_hat, info = mm.pnp_nlm(y, physics, sigma, strength=strength)
            return x_hat, info["time"]
        tuned("pnp_nlm", pnp_strengths, run_pnp, lambda strength: f"strength {strength}")
    return results


def plot_ranking(summary, input_psnr, path, show):
    """Horizontal bars of mean PSNR per method, best at the top, colored by family."""
    ranked = sorted(summary, key=lambda row: row["psnr"])
    fig, ax = plt.subplots(figsize=(9, 7))
    positions = np.arange(len(ranked))
    for pos, row in zip(positions, ranked):
        ax.barh(pos, row["psnr"], height=0.7, color=FAMILIES[FAMILY_OF[row["key"]]])
        # Labels sit right of the bar end, or right of zero for a negative bar, clear of the method names.
        ax.text(max(row["psnr"], 0) + 0.25, pos, f"{row['psnr']:.2f}", va="center", ha="left",
                fontsize=10, color=INK_2)
    ax.axvline(input_psnr, color=INK_2, linestyle="--", linewidth=1)
    ax.text(input_psnr, len(ranked) - 0.4, " blurred input", color=INK_2, fontsize=10, va="bottom")
    ax.set_yticks(positions, [LABELS[row["key"]] for row in ranked], color=INK)
    ax.set_xlabel("PSNR (dB), mean over the three Set3C images", color=INK)
    low = min(0, min(row["psnr"] for row in ranked)) - 1
    ax.set_xlim(low, max(row["psnr"] for row in ranked) + 2.5)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in FAMILIES.values()]
    ax.legend(handles, FAMILIES.keys(), frameon=False, fontsize=10, labelcolor=INK_2,
              loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=3)
    ax.set_title("Deblurring methods ranked by PSNR", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_crops(x, y, results, path, show, crop=(slice(64, 192), slice(64, 192))):
    """Zoomed crops of every reconstruction of one image, with PSNR."""
    panels = [("Ground truth", x, None), ("Blurred input", y, psnr(y, x).item())]
    panels += [(LABELS[key], results[key][0], psnr(results[key][0], x).item())
               for key, _, _ in METHODS if key in results]
    rows = -(-len(panels) // 7)
    fig, axes = plt.subplots(rows, 7, figsize=(17, 2.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, img, value) in zip(axes.flat, panels):
        image = to_image(img)[crop]
        ax.imshow(image.squeeze(-1) if image.shape[-1] == 1 else image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title if value is None else f"{title}\n{value:.2f} dB", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def plot_semiconvergence(y, H, x, input_psnr, path, show):
    """PSNR of the ML iterations: it rises, peaks, then falls as the noise is fitted."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (name, function), color, marker in zip(
            [("Landweber", mm.landweber), ("Richardson–Lucy", mm.richardson_lucy)],
            ["#2a78d6", "#eb6834"], ["o", "s"]):
        _, info = function(y, H, n_iter=100, x_gt=x)
        iters = np.arange(1, len(info["psnr"]) + 1)
        ax.plot(iters, info["psnr"], color=color, marker=marker, markevery=10, markersize=5, linewidth=1.6,
                label=f"{name} (best {max(info['psnr']):.2f} dB at iteration {info['best_iter']})")
    ax.axhline(input_psnr, color=INK_2, linestyle="--", linewidth=1)
    ax.text(100, input_psnr, "blurred input ", color=INK_2, fontsize=10, ha="right", va="bottom")
    ax.set_xlabel("Iteration", color=INK)
    ax.set_ylabel("PSNR (dB)", color=INK)
    ax.set_title("Maximum likelihood without a prior: stop early or fit the noise", color=INK, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = dinv.utils.get_device()
    transform = transforms.Compose([transforms.CenterCrop(args.img_size), transforms.ToTensor()])
    kernel = load_degradation("Levin09.npy", DEG_DIR / "kernels", index=args.kernel_index)
    kernel = kernel.unsqueeze(0).unsqueeze(0)
    dataset = load_dataset("set3c", transform=transform, data_dir=DATA_DIR)
    names = sorted(p.stem for p in (DATA_DIR / "set3c" / "0").glob("*.png"))  # ImageFolder order
    images = torch.stack([dataset[i] for i in range(len(names))]).to(device)
    physics = dinv.physics.BlurFFT(
        img_size=(3, args.img_size, args.img_size),
        filter=kernel,
        device=device,
        noise_model=dinv.physics.GaussianNoise(sigma=args.noise),
    )
    ssim = dinv.metric.SSIM()

    rows, input_psnrs = [], []
    for i, name in enumerate(names):
        x = images[i : i + 1]
        torch.manual_seed(0)
        y = physics(x)
        input_psnrs.append(psnr(y, x).item())
        train = torch.cat([images[:i], images[i + 1 :]])
        print(f"{name}: input {input_psnrs[-1]:.2f} dB, running {len(METHODS)} methods...", flush=True)
        start = time.perf_counter()
        results = run_methods(x, y, physics, kernel, train, args.noise)
        print(f"  done in {time.perf_counter() - start:.0f} s", flush=True)

        image_dir = OUT_DIR / name
        image_dir.mkdir(exist_ok=True)
        plt.imsave(image_dir / "ground_truth.png", to_image(x))
        plt.imsave(image_dir / "blurred_input.png", to_image(y))
        for key, label, family in METHODS:
            x_hat, parameter, seconds = results[key]
            plt.imsave(image_dir / f"{key}.png", to_image(x_hat))
            rows.append({"image": name, "key": key, "method": label, "family": family, "parameter": parameter,
                         "psnr": psnr(x_hat, x).item(), "ssim": ssim(x_hat.clamp(0, 1), x).item(), "time": seconds})
        if i == 0:
            plot_crops(x, y, results, OUT_DIR / f"crops_{name}.png", args.show)
            plot_semiconvergence(y, mm.blur_transfer(physics, y), x, input_psnrs[-1],
                                 OUT_DIR / "ml_semiconvergence.png", args.show)

    with open(OUT_DIR / "results_per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "method", "family", "parameter", "psnr", "ssim", "time"],
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "psnr": f"{row['psnr']:.4f}", "ssim": f"{row['ssim']:.4f}",
                             "time": f"{row['time']:.3f}"})

    summary = []
    for key, label, family in METHODS:
        mine = [row for row in rows if row["key"] == key]
        summary.append({"key": key, "method": label, "family": family,
                        "psnr": float(np.mean([r["psnr"] for r in mine])),
                        "ssim": float(np.mean([r["ssim"] for r in mine])),
                        "time": float(np.mean([r["time"] for r in mine]))})
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "family", "psnr", "ssim", "time"], extrasaction="ignore")
        writer.writeheader()
        for row in sorted(summary, key=lambda r: -r["psnr"]):
            writer.writerow({**row, "psnr": f"{row['psnr']:.4f}", "ssim": f"{row['ssim']:.4f}",
                             "time": f"{row['time']:.3f}"})
    plot_ranking(summary, float(np.mean(input_psnrs)), OUT_DIR / "ranking_psnr.png", args.show)

    print(f"\nMean over {', '.join(names)} (input {np.mean(input_psnrs):.2f} dB):")
    print(f"  {'method':28s} {'family':24s} {'PSNR':>9s} {'SSIM':>6s} {'time':>8s}")
    for row in sorted(summary, key=lambda r: -r["psnr"]):
        print(f"  {row['method']:28s} {row['family']:24s} {row['psnr']:6.2f} dB {row['ssim']:6.3f} {row['time']:7.2f}s")
    print(f"\nSaved figures and CSV files to {OUT_DIR}")


if __name__ == "__main__":
    main()
