"""Image priors and one ADMM solver for MAP deblurring.

Solves

    min_x  1/2 ||A x - y||^2  +  lam * sum_{pixels, channels} phi(|(D x)|)

where A is a circular blur (deepinv ``BlurFFT``), D is the periodic
finite-difference gradient, |.| is the isotropic gradient magnitude at each
pixel and channel (as in deepinv's ``TVPrior``), and phi is the penalty of the
chosen prior.

Splitting z = D x (ADMM, scaled form) gives
    x-step: (A^T A + rho D^T D) x = A^T y + rho D^T (z - u), one FFT solve,
    z-step: shrink each gradient magnitude with the 1-D prox of phi,
    u-step: u <- u + D x - z.
Only the z-step depends on the prior, so all four priors share the same solver.
For the nonconvex hyper-Laplacian, ADMM with a fixed rho oscillates, so rho is
increased geometrically during the iterations (continuation) until it converges.
"""

import time

import torch


class Penalty:
    """Penalty phi(t) on a gradient magnitude t >= 0, with its proximal map."""

    name = ""
    convex = True

    def phi(self, t):
        raise NotImplementedError

    def prox(self, s, a):
        """Elementwise argmin over t >= 0 of  a * phi(t) + 1/2 (t - s)^2."""
        raise NotImplementedError


class Tikhonov(Penalty):
    """phi(t) = t^2: Gaussian prior on gradients."""

    name = "Tikhonov"

    def phi(self, t):
        return t**2

    def prox(self, s, a):
        return s / (1 + 2 * a)


class Huber(Penalty):
    """phi(t) = t^2 / (2 delta) for t <= delta, t - delta/2 above: smoothed TV."""

    name = "Huber"

    def __init__(self, delta=0.02):
        self.delta = delta

    def phi(self, t):
        d = self.delta
        return torch.where(t <= d, t**2 / (2 * d), t - d / 2)

    def prox(self, s, a):
        d = self.delta
        return torch.where(s <= d + a, s * d / (d + a), s - a)


class TotalVariation(Penalty):
    """phi(t) = t: Laplace prior on gradients (isotropic TV)."""

    name = "Total variation"

    def phi(self, t):
        return t

    def prox(self, s, a):
        return (s - a).clamp_min(0)


class HyperLaplacian(Penalty):
    """phi(t) = t^p with 0 < p < 1: heavier-tailed than Laplace, nonconvex."""

    name = "Hyper-Laplacian"
    convex = False

    def __init__(self, p=2 / 3, newton_steps=10):
        self.p = p
        self.newton_steps = newton_steps

    def phi(self, t):
        return t**self.p

    def prox(self, s, a):
        # The minimizer is 0 or the stationary point above the inflection point
        # t_min, where the objective is convex; Newton from t = s reaches that
        # point monotonically. Keep whichever of the two has the lower objective.
        p = self.p
        t_min = (a * p * (1 - p)) ** (1 / (2 - p))
        t = s.clamp_min(t_min)
        for _ in range(self.newton_steps):
            grad = t - s + a * p * t ** (p - 1)
            curv = (1 + a * p * (p - 1) * t ** (p - 2)).clamp_min(1e-8)
            t = (t - grad / curv).clamp_min(t_min)
        keep = a * t**p + 0.5 * (t - s) ** 2 < 0.5 * s**2
        return torch.where(keep, t, torch.zeros_like(t))


def make_penalties(huber_delta=0.02, p=2 / 3):
    """The four priors compared in the project, keyed by short name."""
    return {
        "tikhonov": Tikhonov(),
        "huber": Huber(huber_delta),
        "tv": TotalVariation(),
        "hyper_laplacian": HyperLaplacian(p),
    }


def grad(x):
    """Periodic forward differences, stacked as (horizontal, vertical) in a new last dim."""
    return torch.stack((x.roll(-1, dims=-1) - x, x.roll(-1, dims=-2) - x), dim=-1)


def transfer_function(op, shape, device, dtype):
    """Fourier transfer function of a circular linear operator, from its impulse response."""
    delta = torch.zeros(shape, device=device, dtype=dtype)
    delta[..., 0, 0] = 1
    return torch.fft.fft2(op(delta))


def objective(x, y, H, penalty, lam):
    """F(x) = 1/2 ||A x - y||^2 + lam * sum phi(|D x|), one value per batch element."""
    ax = torch.fft.ifft2(H * torch.fft.fft2(x)).real
    data = 0.5 * ((ax - y) ** 2).flatten(1).sum(1)
    reg = penalty.phi(grad(x).norm(dim=-1)).flatten(1).sum(1)
    return data + lam * reg


def psnr(x, x_gt):
    """PSNR in dB for images in [0, 1], one value per batch element (same as dinv.metric.PSNR)."""
    return -10 * torch.log10(((x - x_gt) ** 2).flatten(1).mean(1))


def admm_deblur(y, physics, penalty, lam, rho=None, rho_growth=None, rho_max=None, max_iter=300, tol=1e-5,
                x_gt=None, x_init=None):
    """Deblur y with the MAP estimate for one penalty.

    :param y: blurred, noisy image (B, C, H, W).
    :param physics: deepinv physics with a circular blur ``A`` (e.g. ``BlurFFT``).
    :param penalty: a :class:`Penalty`.
    :param lam: regularization weight lambda.
    :param rho: starting ADMM penalty parameter; default 10 * lam.
    :param rho_growth: factor applied to rho after every iteration, up to rho_max. Default 1 (fixed rho)
        for convex penalties; for nonconvex ones, ADMM with a fixed rho can oscillate, so rho grows
        (continuation) by default.
    :param rho_max: cap on rho; default 1e4 * lam.
    :param max_iter: maximum number of iterations.
    :param tol: stop when ||x_k+1 - x_k|| / ||x_k|| < tol.
    :param x_gt: ground truth, used only to record PSNR.
    :param x_init: starting image; default y.
    :return: (x, metrics), with metrics in deepinv's format
        {"psnr": [[...]], "cost": [[...]], "residual": [[...]]} for ``plot_curves``,
        plus "time" (seconds) and "iterations".
    """
    rho = 10 * lam if rho is None else rho
    if rho_growth is None:
        rho_growth = 1.0 if penalty.convex else 1.05
    rho_max = 1e4 * lam if rho_max is None else rho_max
    shape, device, dtype = y.shape, y.device, y.dtype
    batch = shape[0]

    H = transfer_function(physics.A, shape, device, dtype)
    Dh = transfer_function(lambda d: grad(d)[..., 0], shape, device, dtype)
    Dv = transfer_function(lambda d: grad(d)[..., 1], shape, device, dtype)

    # The FFT x-step is exact only for a circular blur: check A against H once.
    probe = torch.rand(shape, device=device, dtype=dtype)
    a_fft = torch.fft.ifft2(H * torch.fft.fft2(probe)).real
    a_ref = physics.A(probe)
    if (a_fft - a_ref).norm() > 1e-4 * a_ref.norm():
        raise ValueError("physics.A is not a circular convolution; use BlurFFT.")

    hty = H.conj() * torch.fft.fft2(y)
    dtd = Dh.abs() ** 2 + Dv.abs() ** 2
    denom = H.abs() ** 2 + rho * dtd

    x = (y if x_init is None else x_init).clone()
    z = grad(x)
    u = torch.zeros_like(z)
    metrics = {"psnr": [[] for _ in range(batch)], "cost": [[] for _ in range(batch)],
               "residual": [[] for _ in range(batch)]}

    start = time.perf_counter()
    for it in range(max_iter):
        x_prev = x
        w = z - u
        rhs = hty + rho * (Dh.conj() * torch.fft.fft2(w[..., 0]) + Dv.conj() * torch.fft.fft2(w[..., 1]))
        x = torch.fft.ifft2(rhs / denom).real

        v = grad(x) + u
        s = v.norm(dim=-1, keepdim=True)
        t = penalty.prox(s, lam / rho)
        z = v * torch.where(s > 0, t / s.clamp_min(1e-12), torch.zeros_like(s))
        u = v - z
        if rho_growth > 1 and rho < rho_max:
            new_rho = min(rho * rho_growth, rho_max)
            u = u * (rho / new_rho)  # u is the dual variable scaled by 1/rho
            rho = new_rho
            denom = H.abs() ** 2 + rho * dtd

        residual = (x - x_prev).flatten(1).norm(dim=1) / x_prev.flatten(1).norm(dim=1)
        cost = objective(x, y, H, penalty, lam)
        for b in range(batch):
            metrics["residual"][b].append(residual[b].item())
            metrics["cost"][b].append(cost[b].item())
        if x_gt is not None:
            for b, value in enumerate(psnr(x, x_gt)):
                metrics["psnr"][b].append(value.item())
        if residual.max() < tol:
            break

    metrics["time"] = time.perf_counter() - start
    metrics["iterations"] = it + 1
    if x_gt is None:
        del metrics["psnr"]
    return x, metrics
