# MAP image priors for non-blind deblurring

ECE 771 (Algorithms for Parameter and State Estimation) course project, McMaster University.

Which image prior works best on which type of image? The project recovers images
blurred by a known motion kernel and corrupted by Gaussian noise. Deblurring is
treated as an estimation problem (ML, MAP, MMSE, LMMSE), and 12 classical
estimators, with no deep learning, are compared on Set3C and on 26 test images of
seven types.

## Methods

| Family | Methods |
|---|---|
| MAP with an explicit prior (one shared ADMM solver) | Tikhonov, Huber, total variation, hyper-Laplacian (p = 2/3), wavelet ℓ1 (undecimated Haar) |
| Linear, Gaussian model | Inverse filter, Wiener filter with an estimated or an oracle spectrum |
| Maximum likelihood, stopped early | Landweber, Richardson–Lucy |
| Hierarchical Bayes | Unsupervised Wiener–Hunt (Gibbs sampler) |
| Implicit prior | Plug-and-play with a non-local means denoiser |

The report (`report/methods_report.tex`) lists the methods and derives each one in its appendices.

## Main finding

The best prior follows the shape p of the image's gradient distribution (a
generalized Gaussian fit). The advantage of total variation over Tikhonov falls as
p grows (Spearman correlation −0.87 over the 26 images). The hyper-Laplacian wins
on the sparsest images (p ≤ 0.17); total variation, Huber and plug-and-play win in
the middle range; Tikhonov or Huber win on near-Gaussian textures (p ≥ 0.84).

## Add-on: choosing λ without the ground truth

The comparisons above tune each prior's weight λ against the true image (the
oracle), which a real user cannot do. The add-on tests two rules that need only
the blurred image, the blur and the noise level: the discrepancy principle
(residual = noise power) and Monte-Carlo SURE (minimize Stein's unbiased estimate
of the prediction risk). It reports how much PSNR each loses against the oracle
for the five explicit priors; the rest of the project is unchanged.

## Files

```
deblur/                      library code, imported by the experiments
  priors.py                  MAP penalties and the ADMM solver
  methods.py                 inverse filter, Wiener, Landweber, Richardson–Lucy,
                             Wiener–Hunt, wavelet ℓ1, plug-and-play
  lambda_selection.py        discrepancy principle and Monte-Carlo SURE (add-on)
  paths.py, plotting.py      project folders and the shared figure style
experiments/                 runnable scripts
  run_comparison.py          four priors on one Set3C image: λ sweep, reconstructions
  compare_methods.py         all 12 methods on the three Set3C images
  prepare_image_types.py     builds the 26-image, seven-category test set
  compare_image_types.py     all methods on every image type, gradient-shape analysis
  compare_lambda_selection.py  both λ rules against the oracle λ (add-on)
report/                      LaTeX report (upload the folder, or overleaf.zip, to Overleaf)
results/                     summary tables and figures from the runs
```

## Running

Python 3.11 with the packages in `requirements.txt`; a CPU is enough. Run every
script from the repository root as a module:

```bash
pip install -r requirements.txt
python -m experiments.run_comparison --check-pgd
python -m experiments.compare_methods
python -m experiments.prepare_image_types
python -m experiments.compare_image_types --list
python -m experiments.compare_image_types
python -m experiments.compare_lambda_selection   # add-on
```

DeepInverse downloads Set3C and the Levin et al. motion kernels on first use; the
other test images ship with scikit-image and matplotlib, and two are generated.
On a CPU, `compare_methods` takes about 10 minutes and the full
`compare_image_types` about an hour; `--quick` roughly halves the latter.
The add-on takes about 25 minutes and caches each finished image and prior, so an
interrupted run resumes where it stopped.
