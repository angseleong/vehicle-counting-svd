"""Background models: truncated SVD, mean, median."""

import numpy as np


def video_matrix(frames):
    """Turn (n, h, w) frames into an (h*w, n) float64 matrix, one frame per column."""
    return frames.reshape(len(frames), -1).T.astype(np.float64)


def svd_via_eigh(A):
    """Thin SVD of A from the eigenvalues of A^T A.

    Returns:
        (U, sigma, V). sigma is sorted large to small. U only has the columns
        with sigma > 0, since u_i = A v_i / sigma_i.
    """
    eigvals, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(eigvals)[::-1]
    eigvals, V = eigvals[order], V[:, order]
    sigma = np.sqrt(np.clip(eigvals, 0.0, None))  # round-off bisa bikin negatif
    r = int(np.sum(sigma > sigma[0] * 1e-10)) if sigma[0] > 0 else 0
    U = (A @ V[:, :r]) / sigma[:r]
    return U, sigma, V


def energy(sigma, k):
    """Fraction of sum(sigma^2) kept by the first k values."""
    s2 = sigma.astype(np.float64) ** 2
    return float(s2[:k].sum() / s2.sum())


def lowrank_background(A, U, k):
    """B_k = U_k U_k^T A."""
    Uk = U[:, :k]
    return Uk @ (Uk.T @ A)


def mean_background(A):
    """Per-pixel mean image, repeated for every frame."""
    return np.repeat(A.mean(axis=1, keepdims=True), A.shape[1], axis=1)


def median_background(A):
    """Per-pixel median image, repeated for every frame."""
    return np.repeat(np.median(A, axis=1, keepdims=True), A.shape[1], axis=1)
