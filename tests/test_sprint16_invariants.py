#!/usr/bin/env python3
r"""
Sprint 16 E2E Invariant Test Suite: Principal Component Analysis (PCA) & Whitening
==================================================================================
Curriculum: Linear Algebra (Geometric Foundations & AI/Systems Invariants)
References:
    - Mathematics for Machine Learning (MML Ch. 10, §10.1-10.6)
    - Murphy, Probabilistic Machine Learning (§7.4.5 - PCA & ZCA Whitening)
    - GATE DA PYQs (Covariance Trace, EVR, Reconstruction MSE, Centering Bug)

Architecture:
    5-Tier Test Suite (80 test methods, 0 skipped):
    - Tier 1: Feature Coverage (25 tests) — Pythagorean Var + MSE == Tr(S), Covariance EVD ==
      centered Thin SVD, EVR & reconstruction MSE == sum_{i>k} lam_i, PCA & ZCA whitening Cov=I,
      ZCA Frobenius optimality.
    - Tier 2: Boundary & Corner Cases (25 tests) — Isotropic covariance, rank-1 collinear data,
      zero-variance feature, n=1 degenerate cloud, scaling/orthogonal equivariance, epsilon ridge
      guard on singular eigenvalues.
    - Tier 3: Cross-Feature Combinations (12 tests) — d=500, n=40 Gram trick v_i = (1/sqrt(n lam_i)) X_c^T u_i,
      Eckart-Young rank-k optimality, Mahalanobis distance == whitened Euclidean norm, ZCA symmetry
      & Procrustes proof.
    - Tier 4: Real-World ML & GATE CS/DA Scenarios (10 tests) — Adversarial uncentered PCA bug,
      GATE covariance trace & missing eigenvalue shortcut, GATE reconstruction error shortcut,
      Eigenfaces/batch whitening decorrelation.
    - Tier 5: Static AST & Syntax Integrity (8 tests) — Parses Sprint 16 ThreeDScene script
      resolving repo root via Path(__file__).resolve().parents[1].

Execution:
    /home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint16_invariants.py -v
"""

from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path
import numpy as np


# -----------------------------------------------------------------------------
# Reference Numerical Implementations
# -----------------------------------------------------------------------------
def center_data(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    return X - mu, mu


def pca_evd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Xc, _ = center_data(X)
    n = Xc.shape[0]
    S = (Xc.T @ Xc) / float(n)
    evals, Q = np.linalg.eigh(S)
    idx = np.argsort(evals)[::-1]
    return np.maximum(evals[idx], 0.0), Q[:, idx], S


def pca_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc, _ = center_data(X)
    n = Xc.shape[0]
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    evals = (s**2) / float(n)
    return evals, Vt.T


def pca_gram_trick(Xc: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = Xc.shape[0]
    G = (Xc @ Xc.T) / float(n)
    evals, U = np.linalg.eigh(G)
    idx = np.argsort(evals)[::-1][:k]
    evals_k = evals[idx]
    U_k = U[:, idx]
    V_k = (Xc.T @ U_k) / np.sqrt(float(n) * evals_k)
    return evals_k, V_k


def whitening_matrices(S: np.ndarray, eps: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    evals, Q = np.linalg.eigh(S)
    idx = np.argsort(evals)[::-1]
    evals, Q = evals[idx], Q[:, idx]
    inv_sqrt = np.diag((evals + eps) ** -0.5)
    W_pca = inv_sqrt @ Q.T
    W_zca = Q @ inv_sqrt @ Q.T
    return W_pca, W_zca


# =============================================================================
# TIER 1: FEATURE COVERAGE (25 TESTS)
# =============================================================================

class TestTier1PythagoreanDualOptimality(unittest.TestCase):
    """Tier 1.1: Pythagorean Variance + MSE == Tr(S) < 1e-12 & Dual Optimality."""

    def setUp(self):
        rng = np.random.default_rng(1601)
        Z = rng.normal(size=(60, 2))
        R = np.array([[math.cos(0.55), -math.sin(0.55)], [math.sin(0.55), math.cos(0.55)]])
        X = Z @ np.diag([1.4, 0.45]) @ R.T
        self.Xc, _ = center_data(X)
        self.evals, self.Q, self.S = pca_evd(self.Xc)

    def test_pythagorean_var_plus_mse_equals_trace_across_angles(self):
        tr_s = float(np.trace(self.S))
        for th in np.linspace(0.0, math.pi, 25):
            u = np.array([math.cos(float(th)), math.sin(float(th))])
            proj = self.Xc @ u
            var_u = float(np.mean(proj**2))
            mse_u = float(np.mean(np.sum((self.Xc - np.outer(proj, u)) ** 2, axis=1)))
            self.assertLess(abs(var_u + mse_u - tr_s), 1e-12)

    def test_max_variance_achieved_at_first_eigenvector(self):
        q1 = self.Q[:, 0]
        var_q1 = float(q1 @ self.S @ q1)
        self.assertAlmostEqual(var_q1, float(self.evals[0]), places=13)
        for th in np.linspace(0.0, 2.0 * math.pi, 40):
            u = np.array([math.cos(float(th)), math.sin(float(th))])
            self.assertLessEqual(float(u @ self.S @ u), var_q1 + 1e-13)

    def test_min_reconstruction_mse_achieved_at_first_eigenvector(self):
        q1 = self.Q[:, 0]
        mse_q1 = float(np.mean(np.sum((self.Xc - np.outer(self.Xc @ q1, q1)) ** 2, axis=1)))
        self.assertAlmostEqual(mse_q1, float(self.evals[1]), places=13)
        for th in np.linspace(0.0, 2.0 * math.pi, 40):
            u = np.array([math.cos(float(th)), math.sin(float(th))])
            mse_u = float(np.mean(np.sum((self.Xc - np.outer(self.Xc @ u, u)) ** 2, axis=1)))
            self.assertGreaterEqual(mse_u, mse_q1 - 1e-13)

    def test_orthogonality_of_projection_and_residual(self):
        q1 = self.Q[:, 0]
        proj = np.outer(self.Xc @ q1, q1)
        resid = self.Xc - proj
        dots = np.sum(proj * resid, axis=1)
        np.testing.assert_allclose(dots, np.zeros(len(self.Xc)), atol=1e-13)

    def test_multi_dim_pythagorean_k_subspace_conservation(self):
        rng = np.random.default_rng(1602)
        X = rng.normal(size=(50, 5))
        Xc, _ = center_data(X)
        S = (Xc.T @ Xc) / 50.0
        U, _ = np.linalg.qr(rng.normal(size=(5, 2)))
        var_k = float(np.trace(U.T @ S @ U))
        mse_k = float(np.mean(np.sum((Xc - (Xc @ U) @ U.T) ** 2, axis=1)))
        self.assertLess(abs(var_k + mse_k - float(np.trace(S))), 1e-12)


class TestTier1EVDSVDEquivalence(unittest.TestCase):
    """Tier 1.2: Covariance EVD == Centered Thin SVD Equivalence."""

    def setUp(self):
        rng = np.random.default_rng(1603)
        self.X = rng.normal(size=(80, 6)) @ rng.normal(size=(6, 6)) + rng.normal(size=6)

    def test_eigenvalues_equal_singular_values_squared_over_n(self):
        ev_evd, _, _ = pca_evd(self.X)
        ev_svd, _ = pca_svd(self.X)
        np.testing.assert_allclose(ev_evd, ev_svd, atol=1e-12)

    def test_eigenvector_subspaces_match_up_to_sign(self):
        _, Q_evd, _ = pca_evd(self.X)
        _, V_svd = pca_svd(self.X)
        for j in range(6):
            cos_sim = abs(float(np.dot(Q_evd[:, j], V_svd[:, j])))
            self.assertAlmostEqual(cos_sim, 1.0, places=11)

    def test_principal_components_are_uncorrelated(self):
        Xc, _ = center_data(self.X)
        _, V_svd = pca_svd(self.X)
        Z = Xc @ V_svd
        cov_Z = (Z.T @ Z) / float(len(Xc))
        off_diag = cov_Z - np.diag(np.diag(cov_Z))
        np.testing.assert_allclose(off_diag, np.zeros_like(off_diag), atol=1e-12)

    def test_evd_reconstruction_of_covariance_matrix(self):
        ev_evd, Q_evd, S = pca_evd(self.X)
        np.testing.assert_allclose(Q_evd @ np.diag(ev_evd) @ Q_evd.T, S, atol=1e-12)

    def test_projection_scores_match_svd_u_sigma(self):
        Xc, _ = center_data(self.X)
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        np.testing.assert_allclose(Xc @ Vt.T, U * s, atol=1e-12)


class TestTier1ScreeAndDimensionalityReduction(unittest.TestCase):
    """Tier 1.3: Scree Plot, Explained Variance Ratio & Reconstruction MSE."""

    def setUp(self):
        rng = np.random.default_rng(1604)
        Q_rot, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        Z = rng.normal(size=(100, 5)) @ np.diag([3.0, 2.0, 1.0, 0.2, 0.05])
        self.Xc, _ = center_data(Z @ Q_rot.T)
        self.evals, self.Q, self.S = pca_evd(self.Xc)

    def test_total_variance_equals_sum_of_eigenvalues(self):
        self.assertAlmostEqual(float(np.sum(self.evals)), float(np.trace(self.S)), places=12)

    def test_explained_variance_ratio_sums_to_one(self):
        evr = self.evals / np.sum(self.evals)
        self.assertAlmostEqual(float(np.sum(evr)), 1.0, places=13)
        self.assertTrue(np.all(np.diff(evr) <= 1e-15))

    def test_reconstruction_mse_equals_sum_of_discarded_eigenvalues(self):
        for k in range(1, 5):
            Uk = self.Q[:, :k]
            recon = (self.Xc @ Uk) @ Uk.T
            mse = float(np.mean(np.sum((self.Xc - recon) ** 2, axis=1)))
            expected = float(np.sum(self.evals[k:]))
            self.assertAlmostEqual(mse, expected, places=12)

    def test_full_rank_projection_has_zero_reconstruction_error(self):
        recon = (self.Xc @ self.Q) @ self.Q.T
        np.testing.assert_allclose(recon, self.Xc, atol=1e-12)

    def test_3d_to_2d_flattening_retains_high_evr(self):
        rng = np.random.default_rng(1602)
        Z3 = rng.normal(size=(50, 3)) @ np.diag([1.45, 0.85, 0.22])
        ev3, _, _ = pca_evd(Z3)
        evr_2 = float((ev3[0] + ev3[1]) / np.sum(ev3))
        self.assertGreater(evr_2, 0.95)


class TestTier1PCAvsZCAWhitening(unittest.TestCase):
    """Tier 1.4: PCA Whitening vs ZCA Whitening Exactness & Frobenius Optimality."""

    def setUp(self):
        rng = np.random.default_rng(1605)
        A = np.array([[2.0, 0.9, -0.4], [0.0, 1.2, 0.5], [0.0, 0.0, 0.6]])
        X = rng.normal(size=(90, 3)) @ A
        self.Xc, _ = center_data(X)
        self.S = (self.Xc.T @ self.Xc) / 90.0
        self.W_pca, self.W_zca = whitening_matrices(self.S)

    def test_pca_whitening_produces_identity_covariance(self):
        X_w = self.Xc @ self.W_pca.T
        cov_w = (X_w.T @ X_w) / float(len(self.Xc))
        np.testing.assert_allclose(cov_w, np.eye(3), atol=1e-12)

    def test_zca_whitening_produces_identity_covariance(self):
        X_w = self.Xc @ self.W_zca.T
        cov_w = (X_w.T @ X_w) / float(len(self.Xc))
        np.testing.assert_allclose(cov_w, np.eye(3), atol=1e-12)

    def test_zca_matrix_is_symmetric_positive_definite(self):
        np.testing.assert_allclose(self.W_zca, self.W_zca.T, atol=1e-13)
        eigs = np.linalg.eigvalsh(self.W_zca)
        self.assertTrue(np.all(eigs > 0.0))
        np.testing.assert_allclose(self.W_zca @ self.S @ self.W_zca, np.eye(3), atol=1e-12)

    def test_zca_strictly_minimizes_frobenius_distortion_over_pca(self):
        frob_pca = float(np.linalg.norm(self.Xc @ self.W_pca.T - self.Xc))
        frob_zca = float(np.linalg.norm(self.Xc @ self.W_zca.T - self.Xc))
        self.assertLess(frob_zca, frob_pca)

    def test_zca_minimizes_frobenius_distortion_over_random_orthogonal_whiteners(self):
        rng = np.random.default_rng(1606)
        frob_zca = float(np.linalg.norm(self.Xc @ self.W_zca.T - self.Xc))
        for _ in range(15):
            R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            W_rand = R @ self.W_pca
            cov_r = W_rand @ self.S @ W_rand.T
            np.testing.assert_allclose(cov_r, np.eye(3), atol=1e-12)
            frob_r = float(np.linalg.norm(self.Xc @ W_rand.T - self.Xc))
            self.assertGreaterEqual(frob_r, frob_zca - 1e-12)


class TestTier1GramTrickAndCentering(unittest.TestCase):
    """Tier 1.5: High-Dim Gram Trick & Mean-Centering Fundamentals."""

    def test_gram_trick_matches_svd_on_d500_n40(self):
        rng = np.random.default_rng(1607)
        X = rng.normal(size=(40, 500))
        Xc, _ = center_data(X)
        evals_g, V_g = pca_gram_trick(Xc, k=15)
        evals_s, V_s = pca_svd(Xc)
        np.testing.assert_allclose(evals_g, evals_s[:15], atol=1e-11)
        for j in range(15):
            self.assertAlmostEqual(abs(float(np.dot(V_g[:, j], V_s[:, j]))), 1.0, places=10)

    def test_gram_eigenvectors_are_orthonormal_and_satisfy_S_eigeneq(self):
        rng = np.random.default_rng(1608)
        X = rng.normal(size=(40, 500))
        Xc, _ = center_data(X)
        evals_g, V_g = pca_gram_trick(Xc, k=10)
        np.testing.assert_allclose(V_g.T @ V_g, np.eye(10), atol=1e-12)
        S = (Xc.T @ Xc) / 40.0
        np.testing.assert_allclose(S @ V_g, V_g * evals_g, atol=1e-11)

    def test_parallel_axis_covariance_identity(self):
        rng = np.random.default_rng(1609)
        X = rng.normal(size=(50, 4)) + np.array([2.0, -3.0, 1.5, 4.0])
        Xc, mu = center_data(X)
        M_raw = (X.T @ X) / 50.0
        S = (Xc.T @ Xc) / 50.0
        np.testing.assert_allclose(M_raw, S + np.outer(mu, mu), atol=1e-12)

    def test_centered_data_has_zero_column_means(self):
        rng = np.random.default_rng(1610)
        X = rng.uniform(-5.0, 10.0, size=(70, 5))
        Xc, _ = center_data(X)
        np.testing.assert_allclose(Xc.mean(axis=0), np.zeros(5), atol=1e-14)

    def test_whitened_euclidean_distance_equals_mahalanobis_distance(self):
        rng = np.random.default_rng(1611)
        X = rng.normal(size=(80, 3)) @ np.array([[2.0, 0.5, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 0.5]])
        Xc, _ = center_data(X)
        S = (Xc.T @ Xc) / 80.0
        S_inv = np.linalg.inv(S)
        W_pca, W_zca = whitening_matrices(S)
        for i in range(10):
            x = Xc[i]
            d_maha = float(x @ S_inv @ x)
            self.assertAlmostEqual(float(np.sum((W_pca @ x) ** 2)), d_maha, places=12)
            self.assertAlmostEqual(float(np.sum((W_zca @ x) ** 2)), d_maha, places=12)


# =============================================================================
# TIER 2: BOUNDARY & CORNER CASES (25 TESTS)
# =============================================================================

class TestTier2DegenerateClouds(unittest.TestCase):
    """Tier 2.1: Isotropic, Rank-1, Zero-Variance & Single-Sample Clouds."""

    def test_isotropic_identity_covariance_equal_eigenvalues(self):
        # Construct exact orthonormal rows scaled identically -> S == I_3
        U, _ = np.linalg.qr(np.random.default_rng(1612).normal(size=(20, 3)))
        Xc = math.sqrt(20.0) * U
        Xc -= Xc.mean(axis=0)
        # Re-orthogonalize or check any orthogonal matrix with zero-mean columns
        Q = np.array([[1, 1, 1], [1, -1, 0], [-1, 1, -1], [-1, -1, 0]], dtype=float)
        # Use exact orthonormal columns orthogonal to ones
        H = np.eye(4) - 0.25 * np.ones((4, 4))
        Uh, _, _ = np.linalg.svd(H)
        Xc_iso = math.sqrt(4.0) * Uh[:, :3]
        evals, _, S = pca_evd(Xc_iso)
        np.testing.assert_allclose(S, np.eye(3), atol=1e-13)
        np.testing.assert_allclose(evals, np.ones(3), atol=1e-13)

    def test_rank1_collinear_cloud_has_single_nonzero_eigenvalue(self):
        t = np.linspace(-3.0, 3.0, 30)
        dir_v = np.array([1.0, -2.0, 0.5])
        X = np.outer(t, dir_v)
        evals, _, _ = pca_evd(X)
        self.assertGreater(evals[0], 1.0)
        np.testing.assert_allclose(evals[1:], np.zeros(2), atol=1e-13)

    def test_zero_variance_constant_feature_eigenvalue_zero(self):
        rng = np.random.default_rng(1613)
        X = np.column_stack([rng.normal(size=40), np.full(40, 7.5), rng.normal(size=40)])
        evals, _, _ = pca_evd(X)
        self.assertAlmostEqual(float(evals[-1]), 0.0, places=13)

    def test_all_identical_points_zero_covariance(self):
        X = np.tile(np.array([3.0, -2.0, 1.0]), (25, 1))
        evals, _, S = pca_evd(X)
        np.testing.assert_allclose(S, np.zeros((3, 3)), atol=1e-15)
        np.testing.assert_allclose(evals, np.zeros(3), atol=1e-15)

    def test_single_sample_centered_is_zero(self):
        X = np.array([[4.0, -1.0, 2.0]])
        evals, _, S = pca_evd(X)
        np.testing.assert_allclose(S, np.zeros((3, 3)), atol=1e-15)
        np.testing.assert_allclose(evals, np.zeros(3), atol=1e-15)


class TestTier2EquivariancesAndInvariances(unittest.TestCase):
    """Tier 2.2: Translation, Orthogonal Rotation, Permutation & Uniform Scaling."""

    def setUp(self):
        rng = np.random.default_rng(1614)
        self.X = rng.normal(size=(40, 4)) @ np.diag([2.5, 1.2, 0.7, 0.2])

    def test_translation_invariance_of_pca(self):
        shift = np.array([100.0, -50.0, 25.0, 12.0])
        ev1, Q1, S1 = pca_evd(self.X)
        ev2, Q2, S2 = pca_evd(self.X + shift)
        np.testing.assert_allclose(S1, S2, atol=1e-11)
        np.testing.assert_allclose(ev1, ev2, atol=1e-11)
        for j in range(4):
            self.assertAlmostEqual(abs(float(np.dot(Q1[:, j], Q2[:, j]))), 1.0, places=10)

    def test_orthogonal_rotation_equivariance_of_eigenvectors(self):
        R, _ = np.linalg.qr(np.random.default_rng(1615).normal(size=(4, 4)))
        ev1, Q1, _ = pca_evd(self.X)
        ev2, Q2, _ = pca_evd(self.X @ R.T)
        np.testing.assert_allclose(ev1, ev2, atol=1e-11)
        for j in range(4):
            self.assertAlmostEqual(abs(float(np.dot(R @ Q1[:, j], Q2[:, j]))), 1.0, places=10)

    def test_sample_row_permutation_invariance(self):
        perm = np.random.default_rng(1616).permutation(40)
        ev1, _, S1 = pca_evd(self.X)
        ev2, _, S2 = pca_evd(self.X[perm])
        np.testing.assert_allclose(S1, S2, atol=1e-13)
        np.testing.assert_allclose(ev1, ev2, atol=1e-13)

    def test_uniform_scaling_scales_eigenvalues_quadratically(self):
        c = 3.5
        ev1, _, _ = pca_evd(self.X)
        ev2, _, _ = pca_evd(c * self.X)
        np.testing.assert_allclose(ev2, (c**2) * ev1, atol=1e-11)

    def test_non_uniform_feature_scaling_changes_eigenvectors(self):
        _, Q1, _ = pca_evd(self.X)
        D = np.diag([1.0, 1.0, 1.0, 100.0])
        _, Q2, _ = pca_evd(self.X @ D)
        self.assertLess(abs(float(np.dot(Q1[:, 0], Q2[:, 0]))), 0.5)


class TestTier2WhiteningEdgeCases(unittest.TestCase):
    """Tier 2.3: Whitening Stability, Epsilon Guard, Diagonal & 1D Cases."""

    def test_regularized_eps_whitening_handles_near_singular_direction(self):
        rng = np.random.default_rng(1617)
        X = rng.normal(size=(50, 3)) @ np.diag([2.0, 1.0, 1e-8])
        Xc, _ = center_data(X)
        S = (Xc.T @ Xc) / 50.0
        W_pca, W_zca = whitening_matrices(S, eps=1e-4)
        self.assertTrue(np.all(np.isfinite(W_pca)))
        self.assertTrue(np.all(np.isfinite(W_zca)))

    def test_already_white_data_zca_is_identity(self):
        H = np.eye(5) - 0.2 * np.ones((5, 5))
        Uh, _, _ = np.linalg.svd(H)
        Xc = math.sqrt(5.0) * Uh[:, :3]
        S = (Xc.T @ Xc) / 5.0
        _, W_zca = whitening_matrices(S)
        np.testing.assert_allclose(W_zca, np.eye(3), atol=1e-13)

    def test_diagonal_covariance_pca_and_zca_agree_up_to_permutation_sign(self):
        S = np.diag([4.0, 9.0, 1.0])
        W_pca, W_zca = whitening_matrices(S)
        np.testing.assert_allclose(W_zca, np.diag([0.5, 1.0 / 3.0, 1.0]), atol=1e-13)
        np.testing.assert_allclose(W_pca @ S @ W_pca.T, np.eye(3), atol=1e-13)

    def test_1d_whitening_gives_unit_variance(self):
        rng = np.random.default_rng(1618)
        X = rng.normal(loc=5.0, scale=3.0, size=(50, 1))
        Xc, _ = center_data(X)
        S = (Xc.T @ Xc) / 50.0
        _, W_zca = whitening_matrices(S)
        Xw = Xc @ W_zca.T
        self.assertAlmostEqual(float(np.mean(Xw**2)), 1.0, places=13)

    def test_two_points_cloud_exact_rank1_whitening_on_subspace(self):
        X = np.array([[1.0, 2.0], [3.0, 6.0]])
        Xc, _ = center_data(X)
        ev, _ = pca_svd(Xc)
        self.assertAlmostEqual(float(ev[0]), 5.0, places=13)
        self.assertAlmostEqual(float(ev[1]), 0.0, places=13)


class TestTier2ProjectionBoundaryCases(unittest.TestCase):
    """Tier 2.4: k=0, k=d, Projection Idempotence & Norm Contraction."""

    def setUp(self):
        rng = np.random.default_rng(1619)
        self.Xc, _ = center_data(rng.normal(size=(30, 4)))
        self.evals, self.Q, self.S = pca_evd(self.Xc)

    def test_k_zero_projection_mse_equals_trace_S(self):
        mse_0 = float(np.mean(np.sum(self.Xc**2, axis=1)))
        self.assertAlmostEqual(mse_0, float(np.trace(self.S)), places=13)

    def test_projection_matrix_is_symmetric_idempotent(self):
        Uk = self.Q[:, :2]
        P = Uk @ Uk.T
        np.testing.assert_allclose(P, P.T, atol=1e-14)
        np.testing.assert_allclose(P @ P, P, atol=1e-14)
        self.assertAlmostEqual(float(np.trace(P)), 2.0, places=13)

    def test_projection_never_increases_norms(self):
        Uk = self.Q[:, :2]
        P = Uk @ Uk.T
        norms_orig = np.linalg.norm(self.Xc, axis=1)
        norms_proj = np.linalg.norm(self.Xc @ P.T, axis=1)
        self.assertTrue(np.all(norms_proj <= norms_orig + 1e-13))

    def test_projected_variance_monotone_with_k(self):
        vars_k = [float(np.sum(self.evals[:k])) for k in range(5)]
        self.assertTrue(np.all(np.diff(vars_k) >= -1e-14))

    def test_reconstruction_error_monotone_decreasing_with_k(self):
        mses = []
        for k in range(5):
            Uk = self.Q[:, :k]
            recon = (self.Xc @ Uk) @ Uk.T
            mses.append(float(np.mean(np.sum((self.Xc - recon) ** 2, axis=1))))
        self.assertTrue(np.all(np.diff(mses) <= 1e-14))


class TestTier2GramEdgeCases(unittest.TestCase):
    """Tier 2.5: Gram Matrix Symmetry, PSD & Trace Equality."""

    def test_gram_matrix_symmetric_psd(self):
        rng = np.random.default_rng(1620)
        Xc, _ = center_data(rng.normal(size=(25, 100)))
        G = (Xc @ Xc.T) / 25.0
        np.testing.assert_allclose(G, G.T, atol=1e-13)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(G))), -1e-12)

    def test_gram_trace_equals_covariance_trace(self):
        rng = np.random.default_rng(1621)
        Xc, _ = center_data(rng.normal(size=(25, 100)))
        G = (Xc @ Xc.T) / 25.0
        S = (Xc.T @ Xc) / 25.0
        self.assertAlmostEqual(float(np.trace(G)), float(np.trace(S)), places=11)

    def test_gram_always_has_at_least_one_zero_eigenvalue_after_centering(self):
        rng = np.random.default_rng(1622)
        Xc, _ = center_data(rng.normal(size=(20, 80)))
        G = (Xc @ Xc.T) / 20.0
        eigs = np.linalg.eigvalsh(G)
        # Centering forces Xc^T 1 = 0 => G 1 = 0
        self.assertAlmostEqual(float(eigs[0]), 0.0, places=12)

    def test_gram_trick_n_equals_2_high_dim(self):
        rng = np.random.default_rng(1623)
        X = rng.normal(size=(2, 300))
        Xc, _ = center_data(X)
        evals_g, V_g = pca_gram_trick(Xc, k=1)
        evals_s, _ = pca_svd(Xc)
        self.assertAlmostEqual(float(evals_g[0]), float(evals_s[0]), places=10)
        self.assertAlmostEqual(float(np.linalg.norm(V_g[:, 0])), 1.0, places=13)

    def test_gram_and_cov_frobenius_norm_identity(self):
        rng = np.random.default_rng(1624)
        Xc, _ = center_data(rng.normal(size=(30, 120)))
        G = (Xc @ Xc.T) / 30.0
        S = (Xc.T @ Xc) / 30.0
        self.assertAlmostEqual(float(np.linalg.norm(G, "fro")), float(np.linalg.norm(S, "fro")), places=11)


# =============================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS (12 TESTS)
# =============================================================================

class TestTier3CrossFeatures(unittest.TestCase):
    """Tier 3: Eckart-Young Optimality, Gram-Whitening & Subspace Projections."""

    def test_eckart_young_rank_k_frobenius_optimality(self):
        rng = np.random.default_rng(1625)
        Xc, _ = center_data(rng.normal(size=(40, 6)))
        _, Q, _ = pca_evd(Xc)
        k = 3
        X_pca_k = (Xc @ Q[:, :k]) @ Q[:, :k].T
        err_pca = float(np.linalg.norm(Xc - X_pca_k, "fro"))
        # Compare against random rank-k approximations via random orthogonal bases
        for _ in range(10):
            U_rand, _ = np.linalg.qr(rng.normal(size=(6, k)))
            err_rand = float(np.linalg.norm(Xc - (Xc @ U_rand) @ U_rand.T, "fro"))
            self.assertLessEqual(err_pca, err_rand + 1e-12)

    def test_eckart_young_spectral_norm_error_equals_next_singular_value(self):
        rng = np.random.default_rng(1626)
        Xc, _ = center_data(rng.normal(size=(35, 5)))
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        for k in (1, 2, 3):
            Uk = Vt[:k].T
            err_2 = float(np.linalg.norm(Xc - (Xc @ Uk) @ Uk.T, ord=2))
            self.assertAlmostEqual(err_2, float(s[k]), places=12)

    def test_pca_whitened_scores_via_gram_trick_d500_n40(self):
        rng = np.random.default_rng(1627)
        Xc, _ = center_data(rng.normal(size=(40, 500)))
        k = 10
        evals_k, V_k = pca_gram_trick(Xc, k=k)
        Z_white = (Xc @ V_k) / np.sqrt(evals_k)
        cov_w = (Z_white.T @ Z_white) / 40.0
        np.testing.assert_allclose(cov_w, np.eye(k), atol=1e-11)

    def test_zca_is_polar_factor_orthogonal_times_pca_whitening(self):
        rng = np.random.default_rng(1628)
        Xc, _ = center_data(rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4)))
        _, Q, S = pca_evd(Xc)
        W_pca, W_zca = whitening_matrices(S)
        # W_zca = Q @ W_pca
        np.testing.assert_allclose(W_zca, Q @ W_pca, atol=1e-12)

    def test_dual_projection_variance_plus_mse_for_every_k_from_1_to_d(self):
        rng = np.random.default_rng(1629)
        Xc, _ = center_data(rng.normal(size=(60, 5)))
        evals, Q, S = pca_evd(Xc)
        tr_s = float(np.trace(S))
        for k in range(1, 6):
            Uk = Q[:, :k]
            Z = Xc @ Uk
            var_k = float(np.trace((Z.T @ Z) / 60.0))
            mse_k = float(np.mean(np.sum((Xc - Z @ Uk.T) ** 2, axis=1)))
            self.assertLess(abs(var_k + mse_k - tr_s), 1e-12)
            self.assertAlmostEqual(var_k, float(np.sum(evals[:k])), places=12)

    def test_pca_and_zca_whitening_have_equal_determinant(self):
        rng = np.random.default_rng(1630)
        Xc, _ = center_data(rng.normal(size=(60, 3)) @ np.array([[2.0, 0.5, 0.1], [0.0, 1.3, -0.4], [0.0, 0.0, 0.8]]))
        S = (Xc.T @ Xc) / 60.0
        W_pca, W_zca = whitening_matrices(S)
        self.assertAlmostEqual(abs(float(np.linalg.det(W_pca))), abs(float(np.linalg.det(W_zca))), places=12)
        self.assertAlmostEqual(float(np.linalg.det(W_zca)), 1.0 / math.sqrt(float(np.linalg.det(S))), places=12)

    def test_corrcoef_equals_standardized_covariance(self):
        rng = np.random.default_rng(1631)
        X = rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4))
        Xc, _ = center_data(X)
        stds = np.std(Xc, axis=0)
        Xs = Xc / stds
        S_corr = (Xs.T @ Xs) / 50.0
        np.testing.assert_allclose(S_corr, np.corrcoef(X, rowvar=False), atol=1e-13)

    def test_round_trip_unwhitening_recovers_original_centered_data(self):
        rng = np.random.default_rng(1632)
        Xc, _ = center_data(rng.normal(size=(45, 3)) @ np.diag([2.0, 1.0, 0.5]))
        evals, Q, S = pca_evd(Xc)
        W_pca, W_zca = whitening_matrices(S)
        W_pca_inv = Q @ np.diag(evals**0.5)
        W_zca_inv = Q @ np.diag(evals**0.5) @ Q.T
        np.testing.assert_allclose((Xc @ W_pca.T) @ W_pca_inv.T, Xc, atol=1e-12)
        np.testing.assert_allclose((Xc @ W_zca.T) @ W_zca_inv.T, Xc, atol=1e-12)

    def test_subspace_angles_between_pca_and_svd_are_zero(self):
        rng = np.random.default_rng(1633)
        Xc, _ = center_data(rng.normal(size=(60, 6)))
        _, Q, _ = pca_evd(Xc)
        _, V = pca_svd(Xc)
        # Projection matrices onto top-3 span must be identical
        P_evd = Q[:, :3] @ Q[:, :3].T
        P_svd = V[:, :3] @ V[:, :3].T
        np.testing.assert_allclose(P_evd, P_svd, atol=1e-12)

    def test_incremental_variance_decomposition_by_orthogonal_component(self):
        rng = np.random.default_rng(1634)
        Xc, _ = center_data(rng.normal(size=(50, 4)))
        evals, Q, S = pca_evd(Xc)
        total = 0.0
        for j in range(4):
            total += float(Q[:, j] @ S @ Q[:, j])
        self.assertAlmostEqual(total, float(np.trace(S)), places=13)

    def test_pca_preserves_pairwise_distances_when_k_equals_d(self):
        rng = np.random.default_rng(1635)
        Xc, _ = center_data(rng.normal(size=(30, 4)))
        _, Q, _ = pca_evd(Xc)
        Z = Xc @ Q
        d_orig = np.linalg.norm(Xc[:, None, :] - Xc[None, :, :], axis=-1)
        d_rot = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)
        np.testing.assert_allclose(d_rot, d_orig, atol=1e-12)

    def test_whitening_reduces_condition_number_to_one(self):
        rng = np.random.default_rng(1636)
        Xc, _ = center_data(rng.normal(size=(80, 4)) @ np.diag([10.0, 2.0, 0.5, 0.1]))
        S = (Xc.T @ Xc) / 80.0
        self.assertGreater(float(np.linalg.cond(S)), 1e3)
        _, W_zca = whitening_matrices(S)
        S_w = W_zca @ S @ W_zca.T
        self.assertAlmostEqual(float(np.linalg.cond(S_w)), 1.0, places=11)


# =============================================================================
# TIER 4: REAL-WORLD ML & GATE CS/DA SCENARIOS (10 TESTS)
# =============================================================================

class TestTier4MLAndGATEScenarios(unittest.TestCase):
    """Tier 4: Adversarial Uncentered PCA Bug, d >> n Gram & GATE Shortcuts."""

    def test_adversarial_uncentered_pca_bug_hijacks_principal_direction(self):
        rng = np.random.default_rng(1637)
        # True variance strictly along [-1, 1]/sqrt(2), offset far at [5, 5]
        Z = rng.normal(size=(100, 2)) @ np.diag([1.6, 0.2])
        Z -= Z.mean(axis=0)
        R45 = np.array([[-1.0, -1.0], [1.0, -1.0]], dtype=float) / math.sqrt(2.0)
        mu = np.array([5.0, 5.0])
        X_raw = Z @ R45.T + mu

        _, _, Vt_raw = np.linalg.svd(X_raw, full_matrices=False)
        _, Q_cen, _ = pca_evd(X_raw)
        v1_raw = Vt_raw[0]
        q1_true = Q_cen[:, 0]
        mu_hat = mu / np.linalg.norm(mu)

        # Uncentered SVD locks onto mean direction (>0.99 cosine), nearly orthogonal to true spread (<0.15)!
        self.assertGreater(abs(float(np.dot(v1_raw, mu_hat))), 0.98)
        self.assertLess(abs(float(np.dot(v1_raw, q1_true))), 0.15)
        self.assertGreater(abs(float(np.dot(q1_true, R45[:, 0]))), 0.98)

    def test_adversarial_high_dim_d500_n40_gram_exact_recovery(self):
        rng = np.random.default_rng(1638)
        # Low-rank signal + noise in d=500, n=40
        latent = rng.normal(size=(40, 5))
        loadings = rng.normal(size=(5, 500))
        X = latent @ loadings + 0.05 * rng.normal(size=(40, 500))
        Xc, _ = center_data(X)

        evals_g, V_g = pca_gram_trick(Xc, k=5)
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        evals_svd = (s[:5] ** 2) / 40.0
        np.testing.assert_allclose(evals_g, evals_svd, atol=1e-10)
        for j in range(5):
            self.assertAlmostEqual(abs(float(np.dot(V_g[:, j], Vt[j]))), 1.0, places=10)

    def test_gate_trace_missing_eigenvalue_and_mse_shortcut(self):
        # Symmetric 3x3 covariance with diagonal [5, 3, 2] -> Tr(S) = 10
        S = np.array([[5.0, 1.2, 0.4], [1.2, 3.0, -0.3], [0.4, -0.3, 2.0]])
        evals = np.sort(np.linalg.eigvalsh(S))[::-1]
        self.assertAlmostEqual(float(np.sum(evals)), 10.0, places=13)
        lam3_shortcut = 10.0 - float(evals[0] + evals[1])
        self.assertAlmostEqual(lam3_shortcut, float(evals[2]), places=13)

    def test_gate_correlation_pca_on_standardized_features(self):
        rng = np.random.default_rng(1639)
        X = np.column_stack([
            rng.normal(0.0, 100.0, size=60),
            rng.normal(0.0, 0.01, size=60),
            rng.normal(0.0, 1.0, size=60),
        ])
        Xc, _ = center_data(X)
        Xs = Xc / np.std(Xc, axis=0)
        evals_corr, _, _ = pca_evd(Xs)
        self.assertAlmostEqual(float(np.sum(evals_corr)), 3.0, places=12)

    def test_gate_pca_projections_equal_optimal_affine_subspace(self):
        rng = np.random.default_rng(1640)
        X = rng.normal(size=(50, 4)) + np.array([3.0, -1.0, 2.0, 0.5])
        Xc, mu = center_data(X)
        _, Q, _ = pca_evd(X)
        Uk = Q[:, :2]
        X_hat = mu + (Xc @ Uk) @ Uk.T
        mse_pca = float(np.mean(np.sum((X - X_hat) ** 2, axis=1)))
        ev, _, _ = pca_evd(X)
        self.assertAlmostEqual(mse_pca, float(ev[2] + ev[3]), places=12)

    def test_ml_zca_preserves_image_patch_correlation_better_than_pca(self):
        rng = np.random.default_rng(1641)
        # Simulated correlated 8-dim signal patches
        t = np.linspace(0.0, 1.0, 8)
        K_smooth = np.exp(-2.0 * (t[:, None] - t[None, :]) ** 2) + 0.05 * np.eye(8)
        L = np.linalg.cholesky(K_smooth)
        Xc, _ = center_data(rng.normal(size=(120, 8)) @ L.T)
        S = (Xc.T @ Xc) / 120.0
        W_pca, W_zca = whitening_matrices(S)
        # Average cosine similarity between original patch and whitened patch is higher for ZCA
        X_p = Xc @ W_pca.T
        X_z = Xc @ W_zca.T
        cos_p = np.mean(np.sum(Xc * X_p, axis=1) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(X_p, axis=1)))
        cos_z = np.mean(np.sum(Xc * X_z, axis=1) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(X_z, axis=1)))
        self.assertGreater(float(cos_z), float(cos_p))

    def test_ml_barlow_twins_cross_correlation_identity_under_whitening(self):
        rng = np.random.default_rng(1642)
        Xc, _ = center_data(rng.normal(size=(100, 6)) @ rng.normal(size=(6, 6)))
        S = (Xc.T @ Xc) / 100.0
        _, W_zca = whitening_matrices(S)
        Z = Xc @ W_zca.T
        C_zz = (Z.T @ Z) / 100.0
        # Off-diagonal redundancy == 0, diagonal == 1
        loss = float(np.sum((np.diag(C_zz) - 1.0) ** 2) + np.sum((C_zz - np.diag(np.diag(C_zz))) ** 2))
        self.assertLess(loss, 1e-22)

    def test_gate_orthogonal_covariance_after_pca_score_scaling(self):
        rng = np.random.default_rng(1643)
        Xc, _ = center_data(rng.normal(size=(40, 3)) @ np.array([[2.0, 1.0, 0.0], [0.0, 1.5, 0.5], [0.0, 0.0, 0.7]]))
        evals, Q, _ = pca_evd(Xc)
        scores = Xc @ Q
        cov_scores = (scores.T @ scores) / 40.0
        np.testing.assert_allclose(cov_scores, np.diag(evals), atol=1e-12)

    def test_ml_eigenface_reconstruction_from_gram_vectors(self):
        rng = np.random.default_rng(1644)
        # 20 samples in d=256 pixels, intrinsic rank 4
        basis = rng.normal(size=(4, 256))
        X = rng.normal(size=(20, 4)) @ basis + 128.0
        Xc, mu = center_data(X)
        _, V4 = pca_gram_trick(Xc, k=4)
        X_recon = mu + (Xc @ V4) @ V4.T
        np.testing.assert_allclose(X_recon, X, atol=1e-11)

    def test_gate_first_pc_maximizes_sum_of_squared_projections(self):
        rng = np.random.default_rng(1645)
        Xc, _ = center_data(rng.normal(size=(30, 3)))
        _, Q, _ = pca_evd(Xc)
        q1 = Q[:, 0]
        obj_q1 = float(np.sum((Xc @ q1) ** 2))
        for _ in range(15):
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            self.assertLessEqual(float(np.sum((Xc @ u) ** 2)), obj_q1 + 1e-11)


# =============================================================================
# TIER 5: STATIC AST & SYNTAX INTEGRITY (8 TESTS)
# =============================================================================

class TestSprint16ASTAndSyntax(unittest.TestCase):
    """Tier 5: Static AST & ThreeDScene Contract Verification for Sprint 16."""

    REPO_ROOT = Path(__file__).resolve().parents[1]
    SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_16_pca_whitening" / "scene_pca_whitening.py"
    BRIEF_PATH = REPO_ROOT / "linear_algebra" / "sprint_16_pca_whitening" / "brief.md"

    def _get_ast(self) -> ast.Module:
        self.assertTrue(self.SCENE_PATH.exists(), f"Missing scene file: {self.SCENE_PATH}")
        return ast.parse(self.SCENE_PATH.read_text(encoding="utf-8"), filename=str(self.SCENE_PATH))

    def test_no_deprecated_manimlib_symbols(self):
        tree = self._get_ast()
        deprecated = {"CONFIG", "ShowCreation", "TexMobject", "TextMobject", "ApplyMethod"}
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in deprecated:
                found.append((node.id, getattr(node, "lineno", "?")))
            elif isinstance(node, ast.Attribute) and node.attr in deprecated:
                found.append((node.attr, getattr(node, "lineno", "?")))
        self.assertEqual(found, [], f"Deprecated symbols found: {found}")

    def test_required_scene_classes_and_threedscene_inheritance(self):
        tree = self._get_ast()
        classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        expected = {
            "BasePCAWhiteningScene",
            "Act1DualOptimality",
            "Act2Projection3DScree",
            "Act3PCAvsZCAWhitening",
            "Act4UncenteredAndHighDimTrap",
            "PCAWhiteningScene",
        }
        self.assertTrue(expected.issubset(classes.keys()), f"Missing scene classes: {expected - classes.keys()}")
        base_bases = [b.id for b in classes["BasePCAWhiteningScene"].bases if isinstance(b, ast.Name)]
        self.assertIn("ThreeDScene", base_bases)

    def test_semantic_color_palette_constants_declared(self):
        tree = self._get_ast()
        assigns = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        assigns[t.id] = node.value.value
        expected = {
            "I_HAT_COLOR": "#83C167",
            "J_HAT_COLOR": "#FC6255",
            "K_HAT_COLOR": "#58C4DD",
            "VEC_COLOR": "#FFFF00",
            "SUBSPACE_COLOR": "#29ABCA",
            "ERROR_COLOR": "#FF862F",
            "AREA_COLOR": "#9A72AC",
        }
        for k, v in expected.items():
            self.assertEqual(assigns.get(k), v, f"Color constant {k} mismatch")

    def test_threedscene_fixed_in_frame_and_camera_calls_present(self):
        tree = self._get_ast()
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertIn("add_fixed_in_frame_mobjects", attrs)
        self.assertIn("remove_fixed_in_frame_mobjects", attrs)
        self.assertIn("move_camera", attrs)
        self.assertIn("set_camera_orientation", attrs)

    def test_hud_panel_right_angle_value_tracker_and_color_morph_present(self):
        tree = self._get_ast()
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        defs = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertIn("make_hud_panel", defs)
        self.assertIn("RightAngle", names)
        self.assertIn("ValueTracker", names)
        self.assertIn("always_redraw", names)
        self.assertIn("set_color_by_tex", attrs)

    def test_no_forbidden_execution_calls(self):
        tree = self._get_ast()
        forbidden = {"eval", "exec"}
        found = [
            (node.func.id, getattr(node, "lineno", "?"))
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden
        ]
        self.assertEqual(found, [])

    def test_sprint16_constants_and_gram_solver_declared(self):
        tree = self._get_ast()
        assigned = {
            t.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for t in node.targets
            if isinstance(t, ast.Name)
        }
        defs = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"X1_CENT", "S1_COV", "X3_CENT", "W_PCA_1", "W_ZCA_1", "D_HIGH", "N_HIGH"}.issubset(assigned))
        self.assertIn("pca_gram_trick", defs)

    def test_brief_has_all_six_mandatory_sections(self):
        self.assertTrue(self.BRIEF_PATH.exists(), f"Missing brief.md: {self.BRIEF_PATH}")
        text = self.BRIEF_PATH.read_text(encoding="utf-8")
        for heading in (
            "## 1. Geometric Action",
            "## 2. Geometric Invariant",
            "## 3. Algebraic-to-Visual Dictionary",
            "## 4. Textbook Reference Map",
            "## 5. Frontier ML Bridge",
            "## 6. GATE CS/DA 10-Second Invariant Shortcuts",
        ):
            self.assertIn(heading, text, f"Missing mandatory section in brief.md: {heading}")


if __name__ == "__main__":
    unittest.main()
