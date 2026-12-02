"""
README
------
Purpose
    This file implements each result as a multiplication G = F . H in the frequency
    domain, so each filter can be compared with its spatial version on real images:

      Edges (high frequencies)
        derivative theorem    d/dx  <->  j 2 pi u          (gain grows with frequency: high-pass)
        discrete gradient     central difference H = j sin(2 pi v / N); Sobel
                              H = 8j cos^2(pi u / M) sin(2 pi v / N)  (exact DFTs of the kernels)
        discrete Laplacian    H = -4 [sin^2(pi u / M) + sin^2(pi v / N)]
        derivative of Gaussian, Laplacian of Gaussian (band-pass; LoG peak at rho = 1/(sqrt(2) pi sigma)),
        zero crossings of the LoG = edges (Marr-Hildreth)
      Regions (low frequencies, or one band of frequencies)
        low-pass + Otsu       smooth regions, then threshold
        homomorphic filter    log, damp low frequencies (illumination), exp: flattens shading
        Gabor energy          a Gaussian window centered on (u0, v0) in frequency picks out a texture
      Boundary of a region
        Fourier descriptors   DFT of the boundary written as complex numbers x + j y; keeping the first
                              K harmonics gives the shape at a chosen level of detail

    Images are padded (reflect, by the filter's reach) before the DFT so the product gives linear filtering
    rather than circular.

Usage (from the repository root)
    python fourier_edges.py --image data/rgb/images/FudanPed00001.png --sigma 2 --out output/cli
    (prints the spatial-vs-Fourier checks and writes an edge figure; validate.py uses the functions)

Inputs   any image; sigma (pixels) of the Gaussian in the derivative-of-Gaussian and LoG filters
Outputs  <name>_fourier_edges.png in --out (default output/cli), five panels side by side: log spectrum,
         gradient magnitude, LoG, thinned gradient edges, LoG zero crossings

Requirements: numpy, opencv-python
"""
import argparse
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ 
# frequency grid and filtering
# ------------------------------------------------------------------ 
def freq_grid(shape):
    """u (down the rows) and v (across the columns) in cycles per pixel, DFT order (0, 1/M, ..., -1/M)."""
    M, N = shape[:2]
    return np.meshgrid(np.fft.fftfreq(M), np.fft.fftfreq(N), indexing="ij")


def filter_fourier(f, H_fn, pad=0, border=cv2.BORDER_REFLECT_101):
    """g = IDFT(DFT(f_padded) . H) cropped back to f's size. H_fn(shape) builds the transfer function
    for the padded size. pad=0 gives the circular (periodic) result."""
    f = f.astype(np.float64)
    fp = cv2.copyMakeBorder(f, pad, pad, pad, pad, border) if pad else f
    G = np.fft.fft2(fp) * H_fn(fp.shape)
    g = np.fft.ifft2(G)
    if pad:
        g = g[pad:-pad, pad:-pad]
    return g


# ------------------------------------------------------------------ 
# transfer functions
# ------------------------------------------------------------------ 
def H_central_diff(shape, axis):
    """DFT of the central difference [f(y+1) - f(y-1)] / 2 along an axis (0 = rows / u, 1 = columns / v)."""
    u, v = freq_grid(shape)
    return 1j * np.sin(2 * np.pi * (u if axis == 0 else v))


def H_sobel(shape, axis):
    """Exact DFT of OpenCV's 3x3 Sobel derivative (cv2.Sobel, correlation form).
    axis=1: d/d(column) = cv2.Sobel(dx=1): smoothing [1, 2, 1] down the rows -> 4 cos^2(pi u),
    difference f(y+1) - f(y-1) across the columns -> 2j sin(2 pi v)."""
    u, v = freq_grid(shape)
    across, along = (v, u) if axis == 1 else (u, v)
    return 4 * np.cos(np.pi * along) ** 2 * 2j * np.sin(2 * np.pi * across)


def H_laplacian5(shape):
    """DFT of the 5-point Laplacian [[0,1,0],[1,-4,1],[0,1,0]] (cv2.Laplacian, ksize=1)."""
    u, v = freq_grid(shape)
    return -4 * (np.sin(np.pi * u) ** 2 + np.sin(np.pi * v) ** 2)


def H_gauss(shape, sigma):
    """Continuous Fourier transform of a unit-area Gaussian: exp(-2 pi^2 sigma^2 rho^2)."""
    u, v = freq_grid(shape)
    return np.exp(-2 * np.pi ** 2 * sigma ** 2 * (u ** 2 + v ** 2))


def H_dog(shape, sigma, axis):
    """Derivative of Gaussian: j 2 pi u . exp(-2 pi^2 sigma^2 rho^2)."""
    u, v = freq_grid(shape)
    return 2j * np.pi * (u if axis == 0 else v) * H_gauss(shape, sigma)


def H_log(shape, sigma):
    """Laplacian of Gaussian: -4 pi^2 rho^2 . exp(-2 pi^2 sigma^2 rho^2) (band-pass)."""
    u, v = freq_grid(shape)
    return -4 * np.pi ** 2 * (u ** 2 + v ** 2) * H_gauss(shape, sigma)


def log_peak_frequency(sigma):
    """Frequency where |H_LoG| is largest: d/drho [rho^2 exp(-2 pi^2 sigma^2 rho^2)] = 0."""
    return 1.0 / (np.sqrt(2) * np.pi * sigma)


def H_gauss_highpass(shape, d0):
    """Gaussian high-pass 1 - exp(-rho^2 / (2 d0^2)) (no ringing, unlike the ideal cut-off)."""
    u, v = freq_grid(shape)
    return 1 - np.exp(-(u ** 2 + v ** 2) / (2 * d0 ** 2))


def H_homomorphic(shape, d0, gamma_low=0.5, gamma_high=1.5, c=1.0):
    """(gamma_high - gamma_low)(1 - exp(-c rho^2 / d0^2)) + gamma_low: damps low frequencies
    (illumination) to gamma_low and boosts high frequencies (reflectance) to gamma_high."""
    u, v = freq_grid(shape)
    return (gamma_high - gamma_low) * (1 - np.exp(-c * (u ** 2 + v ** 2) / d0 ** 2)) + gamma_low


def H_gabor(shape, u0, v0, sigma):
    """Gabor filter: a Gaussian window centered on (u0, v0) in frequency (modulation theorem)."""
    u, v = freq_grid(shape)
    return np.exp(-2 * np.pi ** 2 * sigma ** 2 * ((u - u0) ** 2 + (v - v0) ** 2))


# ------------------------------------------------------------------ 
# edges
# ------------------------------------------------------------------ 
def to_gray(img):
    return (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float64)


def gradient(f, sigma):
    """Derivative-of-Gaussian gradient computed in frequency: (g_rows, g_cols, magnitude, angle)."""
    pad = int(np.ceil(4 * sigma)) + 1
    gx = filter_fourier(f, lambda s: H_dog(s, sigma, 0), pad).real
    gy = filter_fourier(f, lambda s: H_dog(s, sigma, 1), pad).real
    return gx, gy, np.hypot(gx, gy), np.arctan2(gx, gy)


def laplacian_of_gaussian(f, sigma):
    pad = int(np.ceil(4 * sigma)) + 1
    return filter_fourier(f, lambda s: H_log(s, sigma), pad).real


def zero_crossings(z, strength=None):
    """Pixels where z changes sign to the right or below, with a jump larger than `strength`
    (default: the mean |z|). The pixel on the negative side of each crossing is marked."""
    if strength is None:
        strength = np.abs(z).mean()
    out = np.zeros(z.shape, bool)
    for dz, sl_a, sl_b in ((z[:, 1:] - z[:, :-1], (slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                           (z[1:, :] - z[:-1, :], (slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
        a, b = z[sl_a], z[sl_b]
        cross = (np.sign(a) != np.sign(b)) & (np.abs(dz) > strength)
        out[sl_a] |= cross & (a < 0)
        out[sl_b] |= cross & (b < 0)
    return out


def nonmax_suppress(mag, angle):
    """Thin gradient-magnitude ridges to 1 px: keep pixels that are a maximum along the gradient direction."""
    q = (np.round(angle / (np.pi / 4)) % 4).astype(int)      # 0: across columns, 1: diagonal, 2: down rows, 3: anti-diagonal
    p = np.pad(mag, 1)
    H, W = mag.shape
    off = {0: ((0, 1), (0, -1)), 1: ((1, 1), (-1, -1)), 2: ((1, 0), (-1, 0)), 3: ((1, -1), (-1, 1))}
    keep = np.zeros(mag.shape, bool)
    for k, ((a1, b1), (a2, b2)) in off.items():
        n1 = p[1 + a1:1 + a1 + H, 1 + b1:1 + b1 + W]
        n2 = p[1 + a2:1 + a2 + H, 1 + b2:1 + b2 + W]
        keep |= (q == k) & (mag >= n1) & (mag >= n2)
    return keep


def fourier_edges(img, sigma=2.0, high_frac=0.2):
    """A complete edge map from frequency-domain filtering: derivative-of-Gaussian magnitude,
    thinned by non-maximum suppression, thresholded at high_frac of its 99th percentile."""
    f = to_gray(img)
    _, _, mag, ang = gradient(f, sigma)
    thin = nonmax_suppress(mag, ang)
    return thin & (mag > high_frac * np.percentile(mag, 99)), mag


# ------------------------------------------------------------------ 
# regions
# ------------------------------------------------------------------ 
def lowpass_regions(f, sigma):
    """Low-pass in frequency (Gaussian), then Otsu's threshold: two regions of homogeneous intensity."""
    pad = int(np.ceil(4 * sigma)) + 1
    s = filter_fourier(f, lambda sh: H_gauss(sh, sigma), pad).real
    s8 = np.clip(s, 0, 255).astype(np.uint8)
    th, m = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return m > 0, s, th


def homomorphic(f, d0=0.01, gamma_low=0.5, gamma_high=1.5):
    """exp(IDFT(H . DFT(log(1 + f)))) - 1, rescaled to 0..255."""
    pad = int(np.ceil(0.5 / d0)) if d0 > 0 else 0
    pad = min(pad, min(f.shape) - 1)
    z = np.log1p(f.astype(np.float64))
    s = filter_fourier(z, lambda sh: H_homomorphic(sh, d0, gamma_low, gamma_high), pad).real
    g = np.expm1(s)
    return 255 * (g - g.min()) / max(g.max() - g.min(), 1e-12)


def gabor_energy(f, u0, v0, sigma, smooth=None):
    """Local energy |f * g| of one Gabor band, smoothed by a Gaussian (also applied in frequency)."""
    smooth = smooth or 2 * sigma
    pad = int(np.ceil(3 * max(sigma, smooth))) + 1
    e = np.abs(filter_fourier(f - f.mean(), lambda s: H_gabor(s, u0, v0, sigma), pad))
    return filter_fourier(e, lambda s: H_gauss(s, smooth), pad).real


# ------------------------------------------------------------------ 
# Fourier descriptors
# ------------------------------------------------------------------ 
def fourier_descriptors(contour):
    """Boundary points (K x 2, columns x and rows y) -> complex DFT coefficients Z(n) / K."""
    z = contour[:, 0].astype(np.float64) + 1j * contour[:, 1].astype(np.float64)
    return np.fft.fft(z) / len(z)


def reconstruct(Z, n_harmonics):
    """Boundary from the harmonics |n| <= n_harmonics (a low-pass filter on the boundary)."""
    K = len(Z)
    keep = np.zeros(K, bool)
    keep[: n_harmonics + 1] = True
    if n_harmonics > 0:
        keep[-n_harmonics:] = True
    z = np.fft.ifft(np.where(keep, Z, 0) * K)
    return np.stack([z.real, z.imag], 1)


def descriptor_error(contour, n_harmonics):
    """Mean and max distance (pixels) between the boundary and its n-harmonic reconstruction."""
    rec = reconstruct(fourier_descriptors(contour), n_harmonics)
    d = np.hypot(*(rec - contour.astype(np.float64)).T)
    return float(d.mean()), float(d.max())


# ------------------------------------------------------------------ 
# checks against spatial filtering
# ------------------------------------------------------------------ 
def spatial_checks(f):
    """Largest |spatial - Fourier| for the filters whose DFT is known exactly, plus the LoG
    formula against SciPy's sampled LoG kernel. f: gray image (float)."""
    out = {}
    for axis, dx, dy in ((1, 1, 0), (0, 0, 1)):
        sp = cv2.Sobel(f, cv2.CV_64F, dx, dy, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        fo = filter_fourier(f, lambda s: H_sobel(s, axis), 1)
        out[f"sobel_axis{axis}"] = dict(max_abs_diff=float(np.abs(sp - fo.real).max()), max_imag=float(np.abs(fo.imag).max()))
    sp = cv2.Laplacian(f, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
    fo = filter_fourier(f, H_laplacian5, 1)
    out["laplacian5"] = dict(max_abs_diff=float(np.abs(sp - fo.real).max()), max_imag=float(np.abs(fo.imag).max()))
    try:
        from scipy import ndimage
        for s in (1.0, 2.0, 4.0):
            sp = ndimage.gaussian_laplace(f, s, mode="mirror")
            fo = laplacian_of_gaussian(f, s)
            out[f"log_sigma{s:g}"] = dict(max_abs_diff=float(np.abs(sp - fo).max()),
                                          rel_rms=float(np.sqrt(np.mean((sp - fo) ** 2)) / np.sqrt(np.mean(sp ** 2))))
    except ImportError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser(description="Edges and regions by frequency-domain filtering")
    ap.add_argument("--image", required=True)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--out", default=os.path.join(HERE, "output", "cli"))
    a = ap.parse_args()
    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        ap.error(f"cannot read {a.image}")
    f = to_gray(img)
    for k, v in spatial_checks(f).items():
        print(f"{k:14s} " + "  ".join(f"{kk} {vv:.2e}" for kk, vv in v.items()))
    edges, mag = fourier_edges(img, a.sigma)
    lg = laplacian_of_gaussian(f, a.sigma)
    zc = zero_crossings(lg)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(f))))
    norm = lambda x: (255 * (x - x.min()) / max(np.ptp(x), 1e-12)).astype(np.uint8)
    panels = [norm(spec), norm(mag), norm(lg), (~edges * 255).astype(np.uint8), (~zc * 255).astype(np.uint8)]
    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.image))[0]
    cv2.imwrite(os.path.join(a.out, f"{name}_fourier_edges.png"),
                np.hstack([cv2.copyMakeBorder(p, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=255) for p in panels]))
    print(f"LoG pass band peaks at {log_peak_frequency(a.sigma):.4f} cycles/pixel for sigma = {a.sigma:g}; "
          f"{edges.sum()} edge pixels -> {a.out}")


if __name__ == "__main__":
    main()
