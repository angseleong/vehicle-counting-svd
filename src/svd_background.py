"""Background models: truncated SVD through the eigenvalue problem, mean, and median."""

import numpy as np


def video_matrix(frames):
    """Flatten each frame into one column of the data matrix.

    Args:
        frames: Array of shape ``(n, height, width)``.

    Returns:
        ``float64`` matrix ``A`` of shape ``(height * width, n)``.
    """
    return frames.reshape(len(frames), -1).T.astype(np.float64)


def svd_via_eigh(A):
    """Compute the thin SVD of ``A`` from the eigenvalues of ``A^T A``.

    ``G = A^T A`` is symmetric, so ``np.linalg.eigh`` gives real eigenvalues
    ``lambda_i`` and orthonormal eigenvectors ``v_i``. Then
    ``sigma_i = sqrt(lambda_i)`` and ``u_i = A v_i / sigma_i``.

    Args:
        A: Matrix of shape ``(m, n)``, best with ``m >= n``.

    Returns:
        Tuple ``(U, sigma, V)``. ``sigma`` holds all ``n`` singular values from
        large to small. ``V`` is ``n x n``. ``U`` is ``m x r``, where ``r`` is
        the number of singular values above a relative tolerance, because
        ``u_i`` is undefined when ``sigma_i = 0``.
    """
    eigvals, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(eigvals)[::-1]
    eigvals, V = eigvals[order], V[:, order]
    # Round-off can make zero eigenvalues slightly negative.
    sigma = np.sqrt(np.clip(eigvals, 0.0, None))
    r = int(np.sum(sigma > sigma[0] * 1e-10)) if sigma[0] > 0 else 0
    U = (A @ V[:, :r]) / sigma[:r]
    return U, sigma, V


def energy(sigma, k):
    """Return the fraction of squared singular values kept by rank ``k``.

    Args:
        sigma: Singular values, sorted from large to small.
        k: Rank.

    Returns:
        ``E_k = sum(sigma_i^2, i <= k) / sum(sigma_i^2)``.
    """
    s2 = sigma.astype(np.float64) ** 2
    return float(s2[:k].sum() / s2.sum())


def lowrank_background(A, U, k):
    """Project every frame onto the first ``k`` left singular vectors.

    Args:
        A: Data matrix of shape ``(m, n)``.
        U: Left singular vectors from :func:`svd_via_eigh`.
        k: Rank.

    Returns:
        ``B_k = U_k U_k^T A`` with the shape of ``A``.
    """
    Uk = U[:, :k]
    return Uk @ (Uk.T @ A)


def mean_background(A):
    """Return the per-pixel mean image repeated for every frame."""
    return np.repeat(A.mean(axis=1, keepdims=True), A.shape[1], axis=1)


def median_background(A):
    """Return the per-pixel median image repeated for every frame."""
    return np.repeat(np.median(A, axis=1, keepdims=True), A.shape[1], axis=1)
