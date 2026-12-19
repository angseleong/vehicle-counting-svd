import numpy as np

from src.detection import difference_mask
from src.svd_background import energy, lowrank_background, svd_via_eigh

# Rows are pixels, columns are frames. Pixel 2 has a "vehicle" in frame 3.
A = np.array([[100, 100, 100, 100],
              [50, 50, 200, 50],
              [80, 80, 80, 80]], dtype=np.float64)


def test_worked_example_singular_values():
    _, sigma, _ = svd_via_eigh(A)
    np.testing.assert_allclose(sigma[:3], [319.81, 104.04, 0.0], atol=0.01)
    assert round(energy(sigma, 1), 4) == 0.9043


def test_worked_example_rank1_background_and_mask():
    U, _, _ = svd_via_eigh(A)
    B1 = lowrank_background(A, U, 1)
    expected = [[79.0, 79.0, 136.4, 79.0],
                [82.8, 82.8, 143.0, 82.8],
                [63.2, 63.2, 109.2, 63.2]]
    np.testing.assert_array_equal(np.round(B1, 1), expected)
    mask = difference_mask(A, B1, 40)
    assert list(zip(*np.nonzero(mask))) == [(1, 2)]
    assert round(abs(A[1, 2] - B1[1, 2]), 1) == 57.0


def test_matches_numpy_svd_and_u_is_orthonormal():
    rng = np.random.default_rng(0)
    M = rng.uniform(0, 255, size=(500, 60))
    U, sigma, _ = svd_via_eigh(M)
    ref = np.linalg.svd(M, compute_uv=False)
    assert np.max(np.abs(sigma[:10] - ref[:10]) / ref[:10]) < 1e-6
    np.testing.assert_allclose(U[:, :10].T @ U[:, :10], np.eye(10), atol=1e-8)


def test_brightness_gain_is_rank_one():
    rng = np.random.default_rng(1)
    b = rng.uniform(20, 200, size=300)
    g = 1 + 0.3 * np.sin(2 * np.pi * np.arange(40) / 25)
    M = np.outer(b, g)
    U, sigma, _ = svd_via_eigh(M)
    assert sigma[1] / sigma[0] < 1e-6
    np.testing.assert_allclose(lowrank_background(M, U, 1), M, atol=1e-8)
