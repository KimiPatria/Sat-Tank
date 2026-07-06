"""Optional pre-measurement image enhancement (unsharp masking).

An unsharp mask cannot create information — it redistributes contrast that a
10 m sensor already recorded. Whether that helps the shadow unmixing (crisper
crescent edges) or hurts it (amplified roof texture crossing the noise floor)
is an empirical question, and the whole point of shipping this behind a
toggle is to answer it with evidence: the validation sweep measures both
variants against exact synthetic ground truth, and the scene A/B endpoint
shows both side by side on real chips. No new dependencies: separable
Gaussian in plain numpy (the backend deliberately has no opencv/scipy).
"""

import math

import numpy as np

# One knob-set, fixed on purpose: an A/B is only interpretable if "enhanced"
# means one thing everywhere (display, measurement, validation sweep).
UNSHARP_SIGMA_PX = 1.0
UNSHARP_AMOUNT = 1.2


def _gaussian_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur_axis(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    half = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (half, half)
    p = np.pad(a, pad, mode="reflect")
    out = np.zeros(a.shape, dtype=np.float32)
    for i, w in enumerate(k):
        sl: list[slice] = [slice(None), slice(None)]
        sl[axis] = slice(i, i + a.shape[axis])
        out += np.float32(w) * p[tuple(sl)]
    return out


def gaussian_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    k = _gaussian_kernel(sigma)
    return _blur_axis(_blur_axis(a.astype(np.float32), k, 0), k, 1)


def unsharp(a: np.ndarray, sigma: float = UNSHARP_SIGMA_PX, amount: float = UNSHARP_AMOUNT) -> np.ndarray:
    """Sharpened copy: a + amount * (a - blur(a)). Preserves dtype float32."""
    a32 = a.astype(np.float32)
    return a32 + np.float32(amount) * (a32 - gaussian_blur(a32, sigma))


def unsharp_rgb(rgb_u8: np.ndarray) -> np.ndarray:
    """Display-path variant for HxWx3 uint8 chips — same operator, clipped."""
    out = np.stack([unsharp(rgb_u8[..., c]) for c in range(rgb_u8.shape[-1])], axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8)
