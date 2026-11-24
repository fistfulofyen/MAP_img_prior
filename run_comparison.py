"""Compare four image priors for non-blind deblurring (ECE 771 project).

Follows deepinv's "Image deblurring with Total-Variation (TV) prior" example:
a Set3C image, a motion kernel from Levin et al., and BlurFFT with Gaussian
noise. Every prior is solved as a MAP problem with the same ADMM solver
(deblur_priors.py), so differences in the results come from the prior.

Steps:
  1. Sweep lambda for every prior and record the final PSNR.
  2. Re-run each prior at its best lambda; save the reconstructions and
     convergence curves.
  3. With --check-pgd, also run the deepinv example's TV-PGD at TV's best
     lambda, as a check on the ADMM solver.

Run from this folder in the DL conda environment:
    conda activate DL
    python run_comparison.py
Results are written to ./results.
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import deepinv as dinv
from torchvision import transforms
from deepinv.optim import PGD
from deepinv.optim.data_fidelity import L2
from deepinv.utils.demo import load_dataset, load_degradation

from deblur_priors import admm_deblur, make_penalties

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
DEG_DIR = BASE_DIR / "degradations"
RESULTS_DIR = BASE_DIR / "results"

# One fixed color per prior (categorical slots 1-4) plus a marker, so color is never the only cue.
STYLE = {
    "tikhonov": ("#2a78d6", "o"),
    "huber": ("#eb6834", "s"),
    "tv": ("#1baf7a", "^"),
    "hyper_laplacian": ("#eda100", "D"),
}
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-index", type=int, default=0, help="Set3C image: 0 butterfly, 1 leaves, 2 starfish")
    parser.add_argument("--kernel-index", type=int, default=1, help="Levin et al. motion kernel, 0-7")
    parser.add_argument("--noise", type=float, default=0.05, help="Gaussian noise standard deviation")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--n-lambdas", type=int, default=30, help="lambda values, log-spaced from 1e-4 to 1")
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--huber-delta", type=float, default=0.02)
    parser.add_argument("--p", type=float, default=2 / 3, help="hyper-Laplacian exponent")
    parser.add_argument("--check-pgd", action="store_true", help="also run deepinv's TV-PGD for comparison")
    parser.add_argument("--show", action="store_true", help="show the figures as well as saving them")
    return parser.parse_args()


def setup(args):
    """Load the image and kernel, then blur and add noise, as in the deepinv example."""
    torch.manual_seed(0)
    device = dinv.utils.get_device()
    transform = transforms.Compose([transforms.CenterCrop(args.img_size), transforms.ToTensor()])
    kernel = load_degradation("Levin09.npy", DEG_DIR / "kernels", index=args.kernel_index)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # add batch and channel dimensions
    dataset = load_dataset("set3c", transform=transform, data_dir=DATA_DIR)
    physics = dinv.physics.BlurFFT(
        img_size=(3, args.img_size, args.img_size),
        filter=kernel,
        device=device,
        noise_model=dinv.physics.GaussianNoise(sigma=args.noise),
    )
    x = dataset[args.image_index].unsqueeze(0).to(device)
    y = physics(x)
    return x, y, physics


def sweep_lambda(x, y, physics, penalties, lambdas, max_iter):
    """Final PSNR for every prior and lambda."""
    psnrs = {key: [] for key in penalties}
    for key, penalty in penalties.items():
        start = time.perf_counter()
        for lam in lambdas:
            _, metrics = admm_deblur(y, physics, penalty, float(lam), max_iter=max_iter, x_gt=x)
            psnrs[key].append(metrics["psnr"][0][-1])
        print(f"  {penalty.name:16s} swept in {time.perf_counter() - start:5.1f} s, "
              f"best {max(psnrs[key]):.2f} dB")
    return psnrs


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_sweep(lambdas, psnrs, penalties, path, show):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, penalty in penalties.items():
        color, marker = STYLE[key]
        best = int(np.argmax(psnrs[key]))
        ax.plot(lambdas, psnrs[key], color=color, marker=marker, markersize=5, linewidth=1.6,
                label=f"{penalty.name} (best {psnrs[key][best]:.2f} dB)")
        ax.plot(lambdas[best], psnrs[key][best], marker=marker, markersize=10, color=color,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel(r"Regularization parameter $\lambda$", color=INK)
    ax.set_ylabel("PSNR (dB)", color=INK)
    ax.set_title(r"Reconstruction quality vs. $\lambda$ for each prior", color=INK, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def to_image(t):
    return t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def plot_reconstructions(x, y, results, penalties, path, show):
    panels = [("Ground truth", x, None), ("Blurred input", y, dinv.metric.PSNR()(x, y).item())]
    for key, penalty in penalties.items():
        r = results[key]
        panels.append((f"{penalty.name}, λ = {r['lambda']:.1e}", r["x"], r["psnr"]))
    fig, axes = plt.subplots(2, 3, figsize=(11, 8))
    for ax, (title, img, value) in zip(axes.flat, panels):
        ax.imshow(to_image(img))
        ax.set_title(title if value is None else f"{title}\nPSNR {value:.2f} dB", fontsize=11, color=INK)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def plot_convergence(results, penalties, path, show):
    fig, (ax_psnr, ax_res) = plt.subplots(1, 2, figsize=(11, 4))
    for key, penalty in penalties.items():
        color, marker = STYLE[key]
        metrics = results[key]["metrics"]
        iters = np.arange(1, len(metrics["psnr"][0]) + 1)
        every = max(1, len(iters) // 12)
        kwargs = dict(color=color, marker=marker, markersize=5, markevery=every, linewidth=1.6, label=penalty.name)
        ax_psnr.plot(iters, metrics["psnr"][0], **kwargs)
        ax_res.semilogy(iters, metrics["residual"][0], **kwargs)
    ax_psnr.set_title("PSNR of the iterate (dB)", color=INK, loc="left")
    ax_res.set_title(r"Relative change $\|x_{k+1} - x_k\| \,/\, \|x_k\|$", color=INK, loc="left")
    for ax in (ax_psnr, ax_res):
        ax.set_xlabel("ADMM iteration", color=INK)
        style_axes(ax)
    ax_psnr.legend(frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def run_pgd(x, y, physics, lam, max_iter):
    """The deepinv example's TV-PGD (inexact TV prox with 20 inner iterations)."""
    model = PGD(
        prior=dinv.optim.prior.TVPrior(n_it_max=20),
        data_fidelity=L2(),
        stepsize=1.0,
        lambda_reg=lam,
        early_stop=True,
        max_iter=max_iter,
        verbose=False,
    )
    start = time.perf_counter()
    x_pgd = model(y, physics)
    return x_pgd, time.perf_counter() - start


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    x, y, physics = setup(args)
    penalties = make_penalties(huber_delta=args.huber_delta, p=args.p)
    print(f"Input PSNR: {dinv.metric.PSNR()(x, y).item():.2f} dB")

    # 1. lambda sweep
    lambdas = np.logspace(-4, 0, args.n_lambdas)
    print(f"Sweeping {len(lambdas)} values of lambda for each prior...")
    psnrs = sweep_lambda(x, y, physics, penalties, lambdas, args.max_iter)
    with open(RESULTS_DIR / "lambda_sweep.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lambda"] + list(penalties))
        for i, lam in enumerate(lambdas):
            writer.writerow([f"{lam:.6g}"] + [f"{psnrs[key][i]:.4f}" for key in penalties])
    plot_sweep(lambdas, psnrs, penalties, RESULTS_DIR / "lambda_sweep.png", args.show)

    # 2. each prior at its best lambda
    results = {}
    for key, penalty in penalties.items():
        lam = float(lambdas[int(np.argmax(psnrs[key]))])
        x_hat, metrics = admm_deblur(y, physics, penalty, lam, max_iter=args.max_iter, x_gt=x)
        results[key] = {"lambda": lam, "x": x_hat, "psnr": metrics["psnr"][0][-1], "metrics": metrics}
        plt.imsave(RESULTS_DIR / f"recon_{key}.png", to_image(x_hat))
    plt.imsave(RESULTS_DIR / "ground_truth.png", to_image(x))
    plt.imsave(RESULTS_DIR / "blurred_input.png", to_image(y))
    plot_reconstructions(x, y, results, penalties, RESULTS_DIR / "reconstructions.png", args.show)
    plot_convergence(results, penalties, RESULTS_DIR / "convergence.png", args.show)

    with open(RESULTS_DIR / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prior", "best_lambda", "psnr_db", "iterations", "time_s"])
        for key, penalty in penalties.items():
            r = results[key]
            writer.writerow([penalty.name, f"{r['lambda']:.6g}", f"{r['psnr']:.4f}",
                             r["metrics"]["iterations"], f"{r['metrics']['time']:.3f}"])

    print("\nBest lambda per prior:")
    print(f"  {'prior':16s} {'lambda':>9s} {'PSNR':>9s} {'iters':>6s} {'time':>7s}")
    for key, penalty in penalties.items():
        r = results[key]
        print(f"  {penalty.name:16s} {r['lambda']:9.2e} {r['psnr']:7.2f} dB {r['metrics']['iterations']:6d} "
              f"{r['metrics']['time']:6.2f}s")

    # 3. optional check against the deepinv example
    if args.check_pgd:
        lam = results["tv"]["lambda"]
        x_pgd, seconds = run_pgd(x, y, physics, lam, args.max_iter)
        print(f"\nTV at lambda = {lam:.2e}: deepinv PGD {dinv.metric.PSNR()(x, x_pgd).item():.2f} dB "
              f"in {seconds:.1f} s, ADMM {results['tv']['psnr']:.2f} dB in {results['tv']['metrics']['time']:.1f} s")

    print(f"\nSaved figures and CSV files to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
