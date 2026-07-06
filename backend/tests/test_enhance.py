"""The numpy unsharp mask: correct as an image operator. Whether it helps
measurement accuracy is deliberately NOT asserted here — that is an empirical
question the validation sweep answers with data either way."""

import numpy as np

from app.cv.enhance import gaussian_blur, unsharp, unsharp_rgb


def test_blur_preserves_constants():
    a = np.full((32, 32), 7.0, dtype=np.float32)
    assert np.allclose(gaussian_blur(a, 1.0), 7.0, atol=1e-4)


def test_blur_reduces_noise_variance():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (64, 64)).astype(np.float32)
    assert gaussian_blur(a, 1.5).var() < a.var() * 0.5


def test_unsharp_steepens_edges():
    a = np.zeros((32, 32), dtype=np.float32)
    a[:, 16:] = 100.0
    sharpened = unsharp(a)
    # the jump across the edge grows (overshoot), away from it nothing changes
    assert sharpened[:, 18:].max() > 100.0
    assert np.allclose(sharpened[:, :8], 0.0, atol=1e-3)


def test_unsharp_preserves_shape_and_mean():
    rng = np.random.default_rng(1)
    a = rng.uniform(400, 2600, (48, 48)).astype(np.float32)
    out = unsharp(a)
    assert out.shape == a.shape
    # unsharp is mean-preserving up to boundary effects
    assert abs(float(out.mean()) - float(a.mean())) < 10.0


def test_unsharp_rgb_stays_uint8():
    rng = np.random.default_rng(2)
    rgb = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    out = unsharp_rgb(rgb)
    assert out.dtype == np.uint8
    assert out.shape == rgb.shape
