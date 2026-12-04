"""Print-sized versions of three report figures, drawn from saved results (no experiment is re-run).

Run from the repository root after compare_methods, compare_image_types and compare_lambda_selection:
    python -m experiments.make_report_figures
Writes, at the width they are printed (the report's text width is 6.5 in):
    report/figures/crops_butterfly.png             Figure 1, every method on a butterfly detail
    report/figures/gradient_shape_vs_tv_gain.png   Figure 3, gradient shape against the TV gain
    report/figures/sweep_butterfly_tv_hyper.png    Figure 4, choosing lambda on the butterfly
"""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import deepinv as dinv
from PIL import Image
from torchvision import transforms
from deepinv.utils.demo import load_dataset, load_degradation

from deblur.paths import DATA_DIR, DEG_DIR, RESULTS_DIR, ROOT
from deblur.plotting import GRID, INK, INK_2, MUTED
from deblur.priors import psnr
from experiments.compare_methods import LABELS

FIG_DIR = ROOT / "report" / "figures"
TEXT_WIDTH = 6.5  # inches
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # categorical palette, fixed order
WINNER_STYLE = {  # best method on an image -> (color, marker)
    "Tikhonov": (SLOT[0], "o"), "Huber": (SLOT[1], "s"), "Total variation": (SLOT[2], "^"),
    "Hyper-Laplacian": (SLOT[3], "D"), "Plug-and-play (NLM)": (SLOT[4], "P"), "Wavelet ℓ1 (Haar)": (SLOT[5], "v"),
}
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "mathtext.fontset": "cm", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
})


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def butterfly_input_psnr():
    """PSNR of the blurred butterfly, with the blur and noise of compare_methods."""
    transform = transforms.Compose([transforms.CenterCrop(256), transforms.ToTensor()])
    kernel = load_degradation("Levin09.npy", DEG_DIR / "kernels", index=1).unsqueeze(0).unsqueeze(0)
    dataset = load_dataset("set3c", transform=transform, data_dir=DATA_DIR)
    physics = dinv.physics.BlurFFT(img_size=(3, 256, 256), filter=kernel, device="cpu",
                                   noise_model=dinv.physics.GaussianNoise(sigma=0.05))
    x = dataset[0].unsqueeze(0)
    torch.manual_seed(0)
    return psnr(physics(x), x).item()


def crops():
    panels = [("ground_truth", "Ground truth"), ("blurred_input", "Blurred input"), ("inverse", "Inverse filter"),
              ("wiener_est", "Wiener (est.)"), ("wiener_oracle", "Wiener (oracle)"), ("tikhonov", "Tikhonov"),
              ("landweber", "Landweber"), ("richardson_lucy", "Richardson–Lucy"), ("wiener_hunt", "Wiener–Hunt"),
              ("huber", "Huber"), ("tv", "Total variation"), ("hyper_laplacian", "Hyper-Laplacian"),
              ("wavelet", "Wavelet $\\ell_1$"), ("pnp_nlm", "Plug-and-play")]
    rows = csv.DictReader(open(RESULTS_DIR / "methods" / "results_per_image.csv", encoding="utf-8"))
    by_label = {r["method"]: float(r["psnr"]) for r in rows if r["image"] == "butterfly"}
    values = {key: by_label[label] for key, label in LABELS.items()}
    values["blurred_input"] = butterfly_input_psnr()
    fig, axes = plt.subplots(2, 7, figsize=(TEXT_WIDTH, 2.4))
    for ax, (key, name) in zip(axes.flat, panels):
        img = np.asarray(Image.open(RESULTS_DIR / "methods" / "butterfly" / f"{key}.png").convert("RGB"))
        h, w = img.shape[:2]
        ax.imshow(img[h // 4: h // 4 + 128, w // 4: w // 4 + 128])
        value = f"{values[key]:.2f}".replace("-", "−") if key != "ground_truth" else ""
        ax.set_title(name if key == "ground_truth" else f"{name}\n{value} dB", fontsize=7, pad=2, linespacing=1.1)
        ax.axis("off")
    fig.subplots_adjust(left=0.003, right=0.997, top=0.88, bottom=0.005, wspace=0.05, hspace=0.36)
    fig.savefig(FIG_DIR / "crops_butterfly.png", dpi=300)
    plt.close(fig)


def gradient_shape():
    rows = list(csv.DictReader(open(RESULTS_DIR / "image_types" / "results_per_image.csv", encoding="utf-8")))
    images = {}
    for r in rows:
        d = images.setdefault(r["image"], {"p": float(r["gradient_shape_p"]), "psnr": {}})
        if r["method"] not in ("Blurred input", "Wiener, oracle spectrum"):
            d["psnr"][r["method"]] = float(r["psnr"])
    fig, ax = plt.subplots(figsize=(0.8 * TEXT_WIDTH, 3.0))
    points = {}
    for name, d in images.items():
        winner = max(d["psnr"], key=d["psnr"].get)
        points.setdefault(winner, []).append((d["p"], d["psnr"]["Total variation"] - d["psnr"]["Tikhonov"], name))
    for method, (color, marker) in WINNER_STYLE.items():
        if method in points:
            pts = points[method]
            ax.scatter([p for p, _, _ in pts], [g for _, g, _ in pts], s=26, color=color, marker=marker,
                       edgecolors="white", linewidths=0.6, zorder=3,
                       label=f"{method.replace(' (NLM)', '').replace(' (Haar)', '')} ({len(pts)})")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    for p, text in ((1, "Laplace\n(total variation)"), (2, "Gaussian\n(Tikhonov)")):
        ax.axvline(p, color=MUTED, linewidth=0.8, linestyle="--")
        ax.text(p, 1.01, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7,
                color=INK_2, linespacing=1.0)
    for p, gain, name in sum(points.values(), []):
        if name in ("starfield", "phantom", "grass", "gravel"):
            offset = (-26, -9) if name == "gravel" else (4, 3 if gain > 0 else -9)
            ax.annotate(name.replace("starfield", "star field"), (p, gain), xytext=offset,
                        textcoords="offset points", fontsize=7, color=INK_2)
    ax.set_xscale("log")
    ax.set_xticks([0.15, 0.25, 0.5, 1, 2], ["0.15", "0.25", "0.5", "1", "2"])
    ax.minorticks_off()
    ax.set_xlim(0.12, 2.4)
    ax.set_ylim(-1.0, 7.9)
    ax.set_xlabel(r"Gradient shape $\hat{p}$ (log scale)")
    ax.set_ylabel("Total variation minus Tikhonov (dB)")
    ax.legend(title="Best method on the image", title_fontsize=7, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 0.99), ncol=2)
    style(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "gradient_shape_vs_tv_gain.png", dpi=300)
    plt.close(fig)


def lambda_sweep():
    rules = {"oracle": ("λ chosen by the oracle (needs the true image)", INK, ":"),
             "disc": ("λ chosen by the discrepancy principle", SLOT[0], "-"),
             "sure": ("λ chosen by Monte-Carlo SURE", SLOT[1], "-")}
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 3.9))
    for row, (key, name) in enumerate([("tv", "Total variation"), ("hyper_laplacian", "Hyper-Laplacian")]):
        r = json.load(open(RESULTS_DIR / "lambda_selection" / "cache" / f"butterfly_{key}.json", encoding="utf-8"))
        lam = [s["lambda"] for s in r["sweep"]]
        ax = axes[row, 0]
        ax.plot(lam, [s["psnr"] for s in r["sweep"]], color=INK_2, marker="o", markersize=2.5, linewidth=1)
        for rule in rules:
            ax.axvline(r[rule]["lambda"], color=rules[rule][1], linestyle=rules[rule][2], linewidth=1.1)
        ax.set_ylabel(f"{name}\nPSNR (dB)")
        ax = axes[row, 1]
        ax.plot(lam, [s["risk"] for s in r["sweep"]], color=INK, linestyle="--", linewidth=1.1, zorder=3)
        ax.plot(lam, [s["sure"] for s in r["sweep"]], color=SLOT[1], marker="o", markersize=2.5, linewidth=1)
        ax.axvline(r["sure"]["lambda"], color=SLOT[1], linewidth=1.1)
        ax.set_yscale("log")
        ax.set_ylabel(r"$\|K(\hat{x}_\lambda - x)\|^2$")
        ax = axes[row, 2]
        ax.plot(lam, [s["residual"] / r["target"] for s in r["sweep"]], color=INK_2, marker="o", markersize=2.5,
                linewidth=1)
        ax.axhline(1, color=MUTED, linewidth=0.8)
        ax.axvline(r["disc"]["lambda"], color=SLOT[0], linewidth=1.1)
        ax.set_ylabel(r"$\|K\hat{x}_\lambda - y\|^2 / N\sigma^2$")
        for ax in axes[row]:
            ax.set_xscale("log")
            style(ax)
    for ax, title in zip(axes[0], ["PSNR against λ", "SURE and the true risk", "Normalized residual"]):
        ax.set_title(title, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("λ")
    handles = [plt.Line2D([], [], color=c, linestyle=ls, linewidth=1.2) for _, c, ls in rules.values()]
    handles.append(plt.Line2D([], [], color=INK, linestyle="--", linewidth=1.2))
    labels = [text for text, _, _ in rules.values()] + ["true prediction risk (middle column)"]
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1), pad=0.3, h_pad=0.6, w_pad=0.8)
    fig.savefig(FIG_DIR / "sweep_butterfly_tv_hyper.png", dpi=300)
    plt.close(fig)


def main():
    crops()
    gradient_shape()
    lambda_sweep()
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
