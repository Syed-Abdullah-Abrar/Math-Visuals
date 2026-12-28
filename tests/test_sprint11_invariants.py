#!/usr/bin/env python3
r"""
Sprint 11 Invariant Test Suite: Spectral Theorem, Rayleigh Quotient & Cholesky
==============================================================================
References:
    - Mathematics for Machine Learning (MML §4.2–4.4)
    - Probabilistic Machine Learning (Murphy PML §7.4.3–7.4.4, §7.4.8, §7.6.3)
    - Erwin Kreyszig — Advanced Engineering Mathematics 10th Ed. (§8.4, §20.2)

Architecture (80 test items, 5 tiers, 0 skipped):
    - Tier 1: Feature Coverage (6 classes x 5 = 30 tests)
    - Tier 2: Boundary & Corner Cases (5 classes x 5 = 25 tests)
    - Tier 3: Cross-Feature Combinations (2 classes x 5 = 10 tests)
    - Tier 4: Real-World ML & GATE CS/DA Scenarios (2 classes x 5 = 10 tests)
    - Tier 5: Static AST & Syntax Integrity (5 tests, Path(__file__).resolve().parents[1])

Execution:
    /home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint11_invariants.py -v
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
S_CANONICAL = np.array([[2.2, 0.9], [0.9, 1.3]], dtype=float)
A_SKEW = np.array([[2.0, 1.2], [0.3, 1.1]], dtype=float)


def rayleigh_quotient(S: np.ndarray, x: np.ndarray) -> float:
    denom = float(np.dot(x, x))
    if denom == 0.0:
        raise ValueError("Rayleigh quotient undefined for zero vector.")
    return float(x @ S @ x) / denom


def cholesky_manual(S: np.ndarray) -> np.ndarray:
    """Genuine Cholesky-Banachiewicz lower-triangular factorization S = L L^T."""
    n = S.shape[0]
    L = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                val = float(S[i, i]) - s
                if val <= 0.0:
                    raise np.linalg.LinAlgError("Matrix is not positive definite")
                L[i, j] = math.sqrt(val)
            else:
                L[i, j] = (float(S[i, j]) - s) / L[j, j]
    return L


def make_random_symmetric(rng: np.random.Generator, n: int) -> np.ndarray:
    B = rng.normal(size=(n, n))
    return 0.5 * (B + B.T)


def make_random_spd(rng: np.random.Generator, n: int, min_eig: float = 0.2) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = rng.uniform(min_eig, min_eig + 5.0, size=n)
    S = Q @ np.diag(eigs) @ Q.T
    return 0.5 * (S + S.T)


# =============================================================================
# TIER 1: FEATURE COVERAGE (30 TESTS)
# =============================================================================

class TestTier1SpectralTheoremCore(unittest.TestCase):
    """Tier 1 Feature 1: Real Eigenvalues & Orthonormal Eigenbasis S = Q Lambda Q^T."""

    def test_canonical_symmetric_real_eigenvalues(self):
        vals = np.linalg.eigvals(S_CANONICAL)
        np.testing.assert_allclose(np.imag(vals), 0.0, atol=1e-15)

    def test_canonical_orthonormal_Q_and_reconstruction(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        np.testing.assert_allclose(Q.T @ Q, np.eye(2), atol=1e-14)
        np.testing.assert_allclose(Q @ Q.T, np.eye(2), atol=1e-14)
        err = float(np.linalg.norm(S_CANONICAL - Q @ np.diag(lam) @ Q.T, "fro"))
        self.assertLess(err, 1e-12)

    def test_random_symmetric_matrices_spectral_reconstruction(self):
        rng = np.random.default_rng(1101)
        for n in (2, 3, 5, 8):
            S = make_random_symmetric(rng, n)
            lam, Q = np.linalg.eigh(S)
            np.testing.assert_allclose(Q.T @ Q, np.eye(n), atol=1e-13)
            err = float(np.linalg.norm(S - Q @ np.diag(lam) @ Q.T, "fro"))
            self.assertLess(err, 1e-12)

    def test_non_symmetric_skewed_eigenvectors_not_orthogonal(self):
        vals, vecs = np.linalg.eig(A_SKEW)
        self.assertEqual(len(vals), 2)
        dot = abs(float(np.dot(np.real(vecs[:, 0]), np.real(vecs[:, 1]))))
        self.assertGreater(dot, 0.3)

    def test_eigenvalue_trace_and_determinant_identities(self):
        rng = np.random.default_rng(1102)
        for n in (3, 4, 6):
            S = make_random_symmetric(rng, n)
            lam = np.linalg.eigvalsh(S)
            self.assertAlmostEqual(float(np.sum(lam)), float(np.trace(S)), places=11)
            self.assertAlmostEqual(float(np.prod(lam)), float(np.linalg.det(S)), places=10)


class TestTier1OuterProductSum(unittest.TestCase):
    """Tier 1 Feature 2: Spectral Rank-1 Outer-Product Sum sum_i lambda_i q_i q_i^T."""

    def test_canonical_outer_product_sum(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        recon = sum(lam[i] * np.outer(Q[:, i], Q[:, i]) for i in range(2))
        np.testing.assert_allclose(recon, S_CANONICAL, atol=1e-14)

    def test_rank_one_projectors_idempotent_and_orthogonal(self):
        _, Q = np.linalg.eigh(S_CANONICAL)
        P0 = np.outer(Q[:, 0], Q[:, 0])
        P1 = np.outer(Q[:, 1], Q[:, 1])
        np.testing.assert_allclose(P0 @ P0, P0, atol=1e-14)
        np.testing.assert_allclose(P1 @ P1, P1, atol=1e-14)
        np.testing.assert_allclose(P0 @ P1, np.zeros((2, 2)), atol=1e-14)
        np.testing.assert_allclose(P0 + P1, np.eye(2), atol=1e-14)

    def test_higher_dim_outer_product_sum(self):
        rng = np.random.default_rng(1103)
        S = make_random_symmetric(rng, 6)
        lam, Q = np.linalg.eigh(S)
        recon = sum(lam[i] * np.outer(Q[:, i], Q[:, i]) for i in range(6))
        self.assertLess(float(np.linalg.norm(S - recon, "fro")), 1e-12)

    def test_matrix_powers_via_spectral_projectors(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        for k in (2, 3, 5):
            S_k_pow = np.linalg.matrix_power(S_CANONICAL, k)
            S_k_spec = sum((lam[i] ** k) * np.outer(Q[:, i], Q[:, i]) for i in range(2))
            np.testing.assert_allclose(S_k_pow, S_k_spec, atol=1e-11)

    def test_inverse_via_spectral_projectors(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        S_inv_spec = sum((1.0 / lam[i]) * np.outer(Q[:, i], Q[:, i]) for i in range(2))
        np.testing.assert_allclose(S_inv_spec @ S_CANONICAL, np.eye(2), atol=1e-13)


class TestTier1QuadraticFormsAndDefiniteness(unittest.TestCase):
    """Tier 1 Feature 3: Quadratic Forms x^T S x across SPD, Indefinite, and PSD."""

    def test_spd_strictly_positive_on_unit_sphere(self):
        rng = np.random.default_rng(1104)
        S = make_random_spd(rng, 4)
        for _ in range(50):
            x = rng.normal(size=4)
            if np.linalg.norm(x) > 0:
                self.assertGreater(float(x @ S @ x), 0.0)

    def test_indefinite_takes_both_signs(self):
        Q = np.array([[0.6, -0.8], [0.8, 0.6]])
        S_indef = Q @ np.diag([2.0, -1.5]) @ Q.T
        self.assertGreater(float(Q[:, 0] @ S_indef @ Q[:, 0]), 0.0)
        self.assertLess(float(Q[:, 1] @ S_indef @ Q[:, 1]), 0.0)

    def test_psd_nonnegative_and_zero_in_nullspace(self):
        v = np.array([3.0, -4.0])
        S_psd = np.outer(v, v)
        rng = np.random.default_rng(1105)
        for _ in range(50):
            x = rng.normal(size=2)
            self.assertGreaterEqual(float(x @ S_psd @ x), -1e-15)
        v_perp = np.array([4.0, 3.0])
        self.assertAlmostEqual(float(v_perp @ S_psd @ v_perp), 0.0, places=13)

    def test_sylvester_leading_principal_minors_spd(self):
        S = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]])
        for k in (1, 2, 3):
            self.assertGreater(float(np.linalg.det(S[:k, :k])), 0.0)
        self.assertTrue(np.all(np.linalg.eigvalsh(S) > 0.0))

    def test_quadratic_form_diagonalizes_in_eigenbasis(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        x = np.array([1.7, -2.3])
        x_tilde = Q.T @ x
        self.assertAlmostEqual(float(x @ S_CANONICAL @ x), float(np.sum(lam * (x_tilde ** 2))), places=13)


class TestTier1RayleighQuotient1000(unittest.TestCase):
    """Tier 1 Feature 4: Rayleigh Quotient Bounds across 1,000 Vectors & Courant-Fischer."""

    def test_rayleigh_bounds_1000_random_vectors_2d(self):
        rng = np.random.default_rng(1106)
        lam = np.linalg.eigvalsh(S_CANONICAL)
        lmin, lmax = float(lam[0]), float(lam[-1])
        X = rng.normal(size=(1000, 2))
        for x in X:
            r = rayleigh_quotient(S_CANONICAL, x)
            self.assertGreaterEqual(r, lmin - 1e-14)
            self.assertLessEqual(r, lmax + 1e-14)

    def test_rayleigh_bounds_1000_random_vectors_5d(self):
        rng = np.random.default_rng(1107)
        S = make_random_symmetric(rng, 5)
        lam = np.linalg.eigvalsh(S)
        lmin, lmax = float(lam[0]), float(lam[-1])
        X = rng.normal(size=(1000, 5))
        for x in X:
            r = rayleigh_quotient(S, x)
            self.assertGreaterEqual(r, lmin - 1e-12)
            self.assertLessEqual(r, lmax + 1e-12)

    def test_rayleigh_exact_extrema_at_plus_minus_eigenvectors(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        for sign in (1.0, -1.0):
            self.assertAlmostEqual(rayleigh_quotient(S_CANONICAL, sign * Q[:, 0]), float(lam[0]), places=14)
            self.assertAlmostEqual(rayleigh_quotient(S_CANONICAL, sign * Q[:, 1]), float(lam[1]), places=14)

    def test_rayleigh_scale_invariance(self):
        x = np.array([1.3, -0.7])
        r1 = rayleigh_quotient(S_CANONICAL, x)
        for c in (0.01, -3.5, 100.0):
            self.assertAlmostEqual(rayleigh_quotient(S_CANONICAL, c * x), r1, places=13)

    def test_courant_fischer_middle_eigenvalue_minmax(self):
        S = np.diag([1.0, 3.0, 7.0])
        # For 2D subspace spanned by e1, e2, max R(u) is 3.0 = lambda_2
        max_on_V12 = max(rayleigh_quotient(S, np.array([math.cos(t), math.sin(t), 0.0])) for t in np.linspace(0, math.pi, 181))
        self.assertAlmostEqual(max_on_V12, 3.0, places=12)
        # On V = span(e2, e3), min R(u) is 3.0 = lambda_2
        min_on_V23 = min(rayleigh_quotient(S, np.array([0.0, math.cos(t), math.sin(t)])) for t in np.linspace(0, math.pi, 181))
        self.assertAlmostEqual(min_on_V23, 3.0, places=12)


class TestTier1CholeskyUniquenessAndSampling(unittest.TestCase):
    """Tier 1 Feature 5: Cholesky S = L L^T Uniqueness, Determinant & Gaussian Sampling."""

    def test_canonical_cholesky_matches_numpy_and_manual(self):
        L_np = np.linalg.cholesky(S_CANONICAL)
        L_man = cholesky_manual(S_CANONICAL)
        np.testing.assert_allclose(L_man, L_np, atol=1e-14)
        np.testing.assert_allclose(L_np @ L_np.T, S_CANONICAL, atol=1e-14)

    def test_cholesky_strictly_lower_triangular_positive_diag(self):
        rng = np.random.default_rng(1108)
        S = make_random_spd(rng, 5)
        L = np.linalg.cholesky(S)
        np.testing.assert_allclose(np.triu(L, k=1), np.zeros((5, 5)), atol=1e-15)
        self.assertTrue(np.all(np.diag(L) > 0.0))

    def test_cholesky_uniqueness_diagonal_positivity(self):
        rng = np.random.default_rng(1109)
        S = make_random_spd(rng, 4)
        L1 = np.linalg.cholesky(S)
        L2 = cholesky_manual(S)
        np.testing.assert_allclose(L1, L2, atol=1e-13)

    def test_cholesky_log_determinant_identity(self):
        rng = np.random.default_rng(1110)
        S = make_random_spd(rng, 6)
        L = np.linalg.cholesky(S)
        logdet_chol = 2.0 * float(np.sum(np.log(np.diag(L))))
        sign, logdet_np = np.linalg.slogdet(S)
        self.assertEqual(sign, 1.0)
        self.assertAlmostEqual(logdet_chol, float(logdet_np), places=12)

    def test_cholesky_gaussian_sampling_empirical_covariance(self):
        rng = np.random.default_rng(1111)
        L = np.linalg.cholesky(S_CANONICAL)
        Z = rng.normal(size=(25000, 2))
        X = Z @ L.T
        cov_emp = np.cov(X, rowvar=False)
        np.testing.assert_allclose(cov_emp, S_CANONICAL, atol=0.04)


class TestTier1JitterAndDiagonalization(unittest.TestCase):
    """Tier 1 Feature 6: Spectral Shift & Cholesky Solve Speedup."""

    def test_diagonal_shift_preserves_eigenvectors(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        eps = 0.25
        lam_s, Q_s = np.linalg.eigh(S_CANONICAL + eps * np.eye(2))
        np.testing.assert_allclose(lam_s, lam + eps, atol=1e-14)
        np.testing.assert_allclose(np.abs(Q_s.T @ Q), np.eye(2), atol=1e-13)

    def test_cholesky_linear_solve_matches_linalg_solve(self):
        rng = np.random.default_rng(1112)
        S = make_random_spd(rng, 5)
        b = rng.normal(size=5)
        L = np.linalg.cholesky(S)
        y = np.linalg.solve(L, b)
        x_chol = np.linalg.solve(L.T, y)
        x_ref = np.linalg.solve(S, b)
        np.testing.assert_allclose(x_chol, x_ref, atol=1e-13)

    def test_rayleigh_derivative_vanishes_at_eigenvectors(self):
        _, Q = np.linalg.eigh(S_CANONICAL)
        for i in range(2):
            u = Q[:, i]
            grad = 2.0 * (S_CANONICAL @ u - rayleigh_quotient(S_CANONICAL, u) * u)
            np.testing.assert_allclose(grad, np.zeros(2), atol=1e-14)

    def test_frobenius_norm_equals_l2_of_eigenvalues(self):
        rng = np.random.default_rng(1113)
        S = make_random_symmetric(rng, 5)
        lam = np.linalg.eigvalsh(S)
        self.assertAlmostEqual(float(np.linalg.norm(S, "fro")), float(np.linalg.norm(lam, 2)), places=13)

    def test_orthogonal_conjugation_invariance_of_rayleigh_range(self):
        rng = np.random.default_rng(1114)
        U, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        S_rot = U @ S_CANONICAL @ U.T
        np.testing.assert_allclose(np.linalg.eigvalsh(S_rot), np.linalg.eigvalsh(S_CANONICAL), atol=1e-13)


# =============================================================================
# TIER 2: BOUNDARY & CORNER CASES (25 TESTS)
# =============================================================================

class TestTier2AdversarialNearPSDCholesky(unittest.TestCase):
    """Tier 2 Boundary 1: Adversarial Near-PSD Matrix (lambda_min = -1e-15) & Jitter."""

    def setUp(self):
        Q = np.array([[0.6, -0.8], [0.8, 0.6]])
        raw = Q @ np.diag([-1e-15, 2.0]) @ Q.T
        self.Sigma_deg = 0.5 * (raw + raw.T)

    def test_near_psd_raises_linalg_error_in_numpy_cholesky(self):
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.cholesky(self.Sigma_deg)

    def test_near_psd_raises_linalg_error_in_manual_cholesky(self):
        with self.assertRaises(np.linalg.LinAlgError):
            cholesky_manual(self.Sigma_deg)

    def test_jitter_1e_minus_6_restores_cholesky(self):
        Sigma_reg = self.Sigma_deg + 1e-6 * np.eye(2)
        L = np.linalg.cholesky(Sigma_reg)
        self.assertTrue(np.all(np.diag(L) > 0.0))
        np.testing.assert_allclose(L @ L.T, Sigma_reg, atol=1e-14)

    def test_exact_rank_deficient_psd_zero_eigenvalue_fails_cholesky(self):
        v = np.array([1.0, 2.0, -1.0])
        S_rank1 = np.outer(v, v)
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.cholesky(S_rank1)

    def test_empirical_outer_product_with_tiny_negative_perturbation(self):
        rng = np.random.default_rng(1120)
        X = rng.normal(size=(3, 5))  # rank <= 3 in R^5
        G = X.T @ X
        G = G - 1e-14 * np.eye(5)
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.cholesky(G)
        L = np.linalg.cholesky(G + 1e-6 * np.eye(5))
        np.testing.assert_allclose(L @ L.T, G + 1e-6 * np.eye(5), atol=1e-13)


class TestTier2RepeatedEigenvaluesAndIdentity(unittest.TestCase):
    """Tier 2 Boundary 2: Degenerate Repeated Eigenvalues, Zero Matrix & Identity."""

    def test_identity_rayleigh_constant_everywhere(self):
        I5 = np.eye(5)
        rng = np.random.default_rng(1121)
        for _ in range(30):
            x = rng.normal(size=5)
            self.assertAlmostEqual(rayleigh_quotient(I5, x), 1.0, places=14)

    def test_zero_matrix_eigenvalues_and_rayleigh(self):
        Z = np.zeros((3, 3))
        np.testing.assert_allclose(np.linalg.eigvalsh(Z), np.zeros(3))
        self.assertAlmostEqual(rayleigh_quotient(Z, np.array([1.0, -2.0, 3.0])), 0.0)

    def test_repeated_eigenvalues_basis_still_orthonormal(self):
        S = 3.5 * np.eye(4)
        lam, Q = np.linalg.eigh(S)
        np.testing.assert_allclose(lam, 3.5 * np.ones(4), atol=1e-14)
        np.testing.assert_allclose(Q.T @ Q, np.eye(4), atol=1e-14)

    def test_1x1_symmetric_cholesky_and_rayleigh(self):
        S1 = np.array([[9.0]])
        L1 = np.linalg.cholesky(S1)
        np.testing.assert_allclose(L1, np.array([[3.0]]))
        self.assertAlmostEqual(rayleigh_quotient(S1, np.array([-4.0])), 9.0)

    def test_zero_vector_raises_in_rayleigh_quotient(self):
        with self.assertRaises(ValueError):
            rayleigh_quotient(S_CANONICAL, np.zeros(2))


class TestTier2NegativeDefiniteAndIndefiniteBoundaries(unittest.TestCase):
    """Tier 2 Boundary 3: Negative Definite, Indefinite & Ill-Conditioned Boundaries."""

    def test_negative_definite_fails_cholesky_negated_succeeds(self):
        S_nd = -S_CANONICAL
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.cholesky(S_nd)
        L = np.linalg.cholesky(-S_nd)
        np.testing.assert_allclose(L @ L.T, S_CANONICAL, atol=1e-14)

    def test_negative_definite_rayleigh_strictly_negative(self):
        S_nd = -S_CANONICAL
        rng = np.random.default_rng(1122)
        for _ in range(50):
            self.assertLess(rayleigh_quotient(S_nd, rng.normal(size=2)), 0.0)

    def test_indefinite_zero_crossing_rayleigh(self):
        S = np.diag([1.0, -1.0])
        self.assertAlmostEqual(rayleigh_quotient(S, np.array([1.0, 1.0])), 0.0, places=15)

    def test_extreme_scale_spd_1e12_and_1e_minus_12(self):
        for scale in (1e12, 1e-12):
            S = scale * S_CANONICAL
            L = np.linalg.cholesky(S)
            np.testing.assert_allclose(L @ L.T, S, rtol=1e-12, atol=1e-12 * scale)

    def test_ill_conditioned_spd_1e8_ratio(self):
        Q = np.array([[0.6, -0.8], [0.8, 0.6]])
        S = Q @ np.diag([1e-8, 1.0]) @ Q.T
        S = 0.5 * (S + S.T)
        L = np.linalg.cholesky(S)
        np.testing.assert_allclose(L @ L.T, S, atol=1e-14)


class TestTier2CholeskyDiagonalBounds(unittest.TestCase):
    """Tier 2 Boundary 4: Cholesky Entry Bounds & Triangular Structure."""

    def test_cholesky_diagonal_bounded_by_sqrt_Sii(self):
        rng = np.random.default_rng(1123)
        S = make_random_spd(rng, 5)
        L = np.linalg.cholesky(S)
        for i in range(5):
            self.assertLessEqual(float(L[i, i]), math.sqrt(float(S[i, i])) + 1e-14)

    def test_cholesky_of_diagonal_matrix_is_sqrt_diagonal(self):
        D = np.diag([4.0, 9.0, 16.0, 25.0])
        np.testing.assert_allclose(np.linalg.cholesky(D), np.diag([2.0, 3.0, 4.0, 5.0]))

    def test_cholesky_of_block_diagonal_is_block_diagonal(self):
        S = np.block([[S_CANONICAL, np.zeros((2, 2))], [np.zeros((2, 2)), 2.0 * S_CANONICAL]])
        L = np.linalg.cholesky(S)
        np.testing.assert_allclose(L[:2, 2:], np.zeros((2, 2)), atol=1e-15)
        np.testing.assert_allclose(L[2:, :2], np.zeros((2, 2)), atol=1e-15)

    def test_jitter_too_small_cannot_rescue_larger_negative_eig(self):
        Q = np.array([[0.6, -0.8], [0.8, 0.6]])
        S_bad = 0.5 * (Q @ np.diag([-1e-4, 2.0]) @ Q.T + (Q @ np.diag([-1e-4, 2.0]) @ Q.T).T)
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.cholesky(S_bad + 1e-6 * np.eye(2))

    def test_cholesky_row_norms_match_diagonal_of_S(self):
        rng = np.random.default_rng(1124)
        S = make_random_spd(rng, 5)
        L = np.linalg.cholesky(S)
        for i in range(5):
            self.assertAlmostEqual(float(np.dot(L[i, :], L[i, :])), float(S[i, i]), places=13)


class TestTier2RayleighBasisAndSymmetryBoundaries(unittest.TestCase):
    """Tier 2 Boundary 5: Standard Basis Diagonal Bounds & Symmetrization."""

    def test_standard_basis_rayleigh_equals_diagonal_entries(self):
        rng = np.random.default_rng(1125)
        S = make_random_symmetric(rng, 5)
        lam = np.linalg.eigvalsh(S)
        for i in range(5):
            e_i = np.zeros(5)
            e_i[i] = 1.0
            r = rayleigh_quotient(S, e_i)
            self.assertAlmostEqual(r, float(S[i, i]), places=14)
            self.assertGreaterEqual(r, float(lam[0]) - 1e-13)
            self.assertLessEqual(r, float(lam[-1]) + 1e-13)

    def test_non_symmetric_quadratic_form_equals_symmetric_part(self):
        S_sym_part = 0.5 * (A_SKEW + A_SKEW.T)
        rng = np.random.default_rng(1126)
        for _ in range(20):
            x = rng.normal(size=2)
            self.assertAlmostEqual(float(x @ A_SKEW @ x), float(x @ S_sym_part @ x), places=14)

    def test_generalized_rayleigh_quotient_bounds(self):
        rng = np.random.default_rng(1127)
        A = make_random_symmetric(rng, 4)
        B = make_random_spd(rng, 4)
        L = np.linalg.cholesky(B)
        L_inv = np.linalg.inv(L)
        C = 0.5 * (L_inv @ A @ L_inv.T + (L_inv @ A @ L_inv.T).T)
        lam = np.linalg.eigvalsh(C)
        for _ in range(100):
            x = rng.normal(size=4)
            gen_r = float(x @ A @ x) / float(x @ B @ x)
            self.assertGreaterEqual(gen_r, float(lam[0]) - 1e-12)
            self.assertLessEqual(gen_r, float(lam[-1]) + 1e-12)

    def test_interlacing_cauchy_submatrix_bounds(self):
        rng = np.random.default_rng(1128)
        S = make_random_symmetric(rng, 5)
        lam_full = np.linalg.eigvalsh(S)
        lam_sub = np.linalg.eigvalsh(S[:4, :4])
        for k in range(4):
            self.assertLessEqual(float(lam_full[k]), float(lam_sub[k]) + 1e-12)
            self.assertLessEqual(float(lam_sub[k]), float(lam_full[k + 1]) + 1e-12)

    def test_eigenvalues_of_spd_inverse_are_reciprocals(self):
        rng = np.random.default_rng(1129)
        S = make_random_spd(rng, 4)
        lam = np.linalg.eigvalsh(S)
        lam_inv = np.linalg.eigvalsh(np.linalg.inv(S))
        np.testing.assert_allclose(np.sort(lam_inv), np.sort(1.0 / lam), atol=1e-12)


# =============================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS (10 TESTS)
# =============================================================================

class TestTier3SpectralCholeskyRayleighCross(unittest.TestCase):
    """Tier 3: Cross-Interactions between Spectral, Cholesky, Whitening & Congruence."""

    def test_whitening_via_cholesky_vs_spectral_inverse_sqrt(self):
        L = np.linalg.cholesky(S_CANONICAL)
        lam, Q = np.linalg.eigh(S_CANONICAL)
        S_inv_sqrt = Q @ np.diag(1.0 / np.sqrt(lam)) @ Q.T
        L_inv = np.linalg.inv(L)
        # Both whiten S_CANONICAL to I, differing only by an orthogonal rotation!
        np.testing.assert_allclose(L_inv @ S_CANONICAL @ L_inv.T, np.eye(2), atol=1e-13)
        np.testing.assert_allclose(S_inv_sqrt @ S_CANONICAL @ S_inv_sqrt.T, np.eye(2), atol=1e-13)
        M_orth = L_inv @ np.linalg.inv(S_inv_sqrt)
        np.testing.assert_allclose(M_orth.T @ M_orth, np.eye(2), atol=1e-13)

    def test_singular_values_of_cholesky_equal_sqrt_eigenvalues_of_S(self):
        rng = np.random.default_rng(1130)
        S = make_random_spd(rng, 5)
        L = np.linalg.cholesky(S)
        s_L = np.linalg.svd(L, compute_uv=False)
        lam_S = np.linalg.eigvalsh(S)
        np.testing.assert_allclose(np.sort(s_L ** 2), np.sort(lam_S), atol=1e-12)

    def test_condition_number_of_S_equals_square_of_L(self):
        L = np.linalg.cholesky(S_CANONICAL)
        self.assertAlmostEqual(float(np.linalg.cond(S_CANONICAL)), float(np.linalg.cond(L)) ** 2, places=11)

    def test_rayleigh_quotient_of_L_T_L_equals_norm_squared_of_Lx(self):
        L = np.linalg.cholesky(S_CANONICAL)
        x = np.array([1.2, -0.5])
        self.assertAlmostEqual(rayleigh_quotient(S_CANONICAL, x), float(np.dot(L.T @ x, L.T @ x) / np.dot(x, x)), places=13)

    def test_sylvester_inertia_preserved_under_congruence(self):
        rng = np.random.default_rng(1131)
        Q = np.array([[0.6, -0.8], [0.8, 0.6]])
        S = Q @ np.diag([3.0, -1.0]) @ Q.T
        P = rng.normal(size=(2, 2))
        while abs(np.linalg.det(P)) < 0.2:
            P = rng.normal(size=(2, 2))
        S_cong = 0.5 * (P.T @ S @ P + (P.T @ S @ P).T)
        eigs_s = np.sort(np.linalg.eigvalsh(S))
        eigs_c = np.sort(np.linalg.eigvalsh(S_cong))
        self.assertLess(eigs_s[0], 0.0)
        self.assertGreater(eigs_s[1], 0.0)
        self.assertLess(eigs_c[0], 0.0)
        self.assertGreater(eigs_c[1], 0.0)


class TestTier3SpectralFunctionsAndProjections(unittest.TestCase):
    """Tier 3: Matrix Exponential, Logarithm, Square Root & Deflation."""

    def test_symmetric_matrix_square_root_matches_spectral(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        S_sqrt = Q @ np.diag(np.sqrt(lam)) @ Q.T
        np.testing.assert_allclose(S_sqrt @ S_sqrt, S_CANONICAL, atol=1e-13)

    def test_spectral_exponential_is_strictly_spd(self):
        rng = np.random.default_rng(1132)
        S = make_random_symmetric(rng, 4)
        lam, Q = np.linalg.eigh(S)
        exp_S = Q @ np.diag(np.exp(lam)) @ Q.T
        L = np.linalg.cholesky(exp_S)
        np.testing.assert_allclose(L @ L.T, exp_S, atol=1e-12)

    def test_cholesky_of_gram_matrix_matches_qr_R_transpose(self):
        rng = np.random.default_rng(1133)
        A = rng.normal(size=(6, 4))
        _, R = np.linalg.qr(A)
        # Canonicalize R diagonal positive
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        R = R * signs[:, None]
        L = np.linalg.cholesky(A.T @ A)
        np.testing.assert_allclose(L, R.T, atol=1e-12)

    def test_rayleigh_ritz_subspace_eigenvalue_bounds(self):
        rng = np.random.default_rng(1134)
        S = make_random_symmetric(rng, 6)
        V, _ = np.linalg.qr(rng.normal(size=(6, 2)))
        H_sub = 0.5 * (V.T @ S @ V + (V.T @ S @ V).T)
        lam_full = np.linalg.eigvalsh(S)
        lam_ritz = np.linalg.eigvalsh(H_sub)
        self.assertGreaterEqual(float(lam_ritz[0]), float(lam_full[0]) - 1e-12)
        self.assertLessEqual(float(lam_ritz[-1]), float(lam_full[-1]) + 1e-12)

    def test_mahalanobis_distance_equals_cholesky_whitened_l2_norm(self):
        rng = np.random.default_rng(1135)
        S = make_random_spd(rng, 4)
        L = np.linalg.cholesky(S)
        x = rng.normal(size=4)
        d_mahal = math.sqrt(float(x @ np.linalg.solve(S, x)))
        d_white = float(np.linalg.norm(np.linalg.solve(L, x), 2))
        self.assertAlmostEqual(d_mahal, d_white, places=13)


# =============================================================================
# TIER 4: REAL-WORLD ML & GATE CS/DA SCENARIOS (10 TESTS)
# =============================================================================

class TestTier4MLApplications(unittest.TestCase):
    """Tier 4 ML: GP Kernel Jitter, Multivariate Gaussian Log-Prob, PCA & Ridge Hessian."""

    def test_ml_gaussian_process_rbf_kernel_jitter_recovery(self):
        # Identical or near-identical points create singular RBF kernel
        xs = np.array([0.0, 0.5, 1.0, 1.0 + 1e-8, 2.0])
        K = np.exp(-0.5 * (xs[:, None] - xs[None, :]) ** 2)
        K_jit = K + 1e-6 * np.eye(len(xs))
        L = np.linalg.cholesky(K_jit)
        np.testing.assert_allclose(L @ L.T, K_jit, atol=1e-13)

    def test_ml_multivariate_gaussian_log_likelihood_via_cholesky(self):
        d = 2
        mu = np.array([1.0, -0.5])
        x = np.array([1.8, 0.2])
        L = np.linalg.cholesky(S_CANONICAL)
        diff = x - mu
        z = np.linalg.solve(L, diff)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        logp_chol = -0.5 * (d * math.log(2.0 * math.pi) + logdet + float(np.dot(z, z)))
        _, logdet_ref = np.linalg.slogdet(S_CANONICAL)
        logp_ref = -0.5 * (d * math.log(2.0 * math.pi) + float(logdet_ref) + float(diff @ np.linalg.solve(S_CANONICAL, diff)))
        self.assertAlmostEqual(logp_chol, logp_ref, places=13)

    def test_ml_pca_variance_maximization_equals_top_eigenvalue(self):
        rng = np.random.default_rng(1140)
        X = rng.normal(size=(500, 4)) @ np.diag([4.0, 2.0, 1.0, 0.3])
        X -= X.mean(axis=0)
        Cov = (X.T @ X) / (len(X) - 1)
        lam, Q = np.linalg.eigh(Cov)
        top_dir = Q[:, -1]
        proj_var = float(np.var(X @ top_dir, ddof=1))
        self.assertAlmostEqual(proj_var, float(lam[-1]), places=12)

    def test_ml_ridge_regression_hessian_guaranteed_spd(self):
        rng = np.random.default_rng(1141)
        X = rng.normal(size=(3, 10))  # underdetermined p > n
        lam_ridge = 1e-3
        H = X.T @ X + lam_ridge * np.eye(10)
        L = np.linalg.cholesky(H)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(H))), lam_ridge - 1e-14)
        np.testing.assert_allclose(L @ L.T, H, atol=1e-13)

    def test_ml_newton_damped_hessian_turns_saddle_into_descent(self):
        H_saddle = np.array([[2.0, 0.0], [0.0, -0.5]])
        g = np.array([1.0, 1.0])
        H_damped = H_saddle + 1.0 * np.eye(2)  # eigs [3.0, 0.5] > 0
        L = np.linalg.cholesky(H_damped)
        p = -np.linalg.solve(L.T, np.linalg.solve(L, g))
        self.assertLess(float(np.dot(g, p)), 0.0)


class TestTier4GATECSDA(unittest.TestCase):
    """Tier 4 GATE CS/DA: 10-Second Shortcuts & Canonical Identities."""

    def test_gate_orthogonal_eigenvector_shortcut_2x2(self):
        S = np.array([[5.0, 2.0], [2.0, 2.0]])
        q1 = np.array([2.0, 1.0]) / math.sqrt(5.0)
        # Verify q1 is eigenvector with lam1 = 6
        np.testing.assert_allclose(S @ q1, 6.0 * q1, atol=1e-14)
        # Second eigenvector must be [-1, 2]/sqrt(5) with lam2 = Tr(S) - 6 = 1
        q2 = np.array([-1.0, 2.0]) / math.sqrt(5.0)
        lam2 = float(np.trace(S)) - 6.0
        np.testing.assert_allclose(S @ q2, lam2 * q2, atol=1e-14)
        self.assertAlmostEqual(float(np.dot(q1, q2)), 0.0, places=15)

    def test_gate_diagonal_entry_bounded_by_eigenvalues(self):
        S = np.array([[4.0, 1.0, -2.0], [1.0, 3.0, 0.5], [-2.0, 0.5, 6.0]])
        lam = np.linalg.eigvalsh(S)
        for d_ii in np.diag(S):
            self.assertGreaterEqual(float(d_ii), float(lam[0]) - 1e-13)
            self.assertLessEqual(float(d_ii), float(lam[-1]) + 1e-13)

    def test_gate_negative_det_symmetric_2x2_implies_indefinite(self):
        S = np.array([[1.0, 2.0], [2.0, 1.0]])
        self.assertLess(float(np.linalg.det(S)), 0.0)
        eigs = np.linalg.eigvalsh(S)
        self.assertLess(float(eigs[0]), 0.0)
        self.assertGreater(float(eigs[1]), 0.0)

    def test_gate_cholesky_entry_hand_calculation(self):
        S = np.array([[4.0, 6.0], [6.0, 13.0]])
        L = cholesky_manual(S)
        np.testing.assert_allclose(L, np.array([[2.0, 0.0], [3.0, 2.0]]), atol=1e-15)
        self.assertAlmostEqual(float(np.linalg.det(S)), float(L[0, 0] * L[1, 1]) ** 2, places=13)

    def test_gate_rayleigh_quotient_of_sum_of_eigenvectors(self):
        lam, Q = np.linalg.eigh(S_CANONICAL)
        u = Q[:, 0] + Q[:, 1]
        self.assertAlmostEqual(rayleigh_quotient(S_CANONICAL, u), 0.5 * float(lam[0] + lam[1]), places=14)


# =============================================================================
# TIER 5: STATIC AST & SYNTAX INTEGRITY (5 TESTS)
# =============================================================================

class TestSprint11ASTAndSyntax(unittest.TestCase):
    """Tier 5: Static AST verification resolving repo root via Path(__file__).resolve().parents[1]."""

    REPO_ROOT = Path(__file__).resolve().parents[1]
    SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_11_spectral_rayleigh_cholesky" / "scene_spectral_rayleigh_cholesky.py"

    def _get_ast(self) -> ast.AST:
        self.assertTrue(self.SCENE_PATH.exists(), f"Missing scene script: {self.SCENE_PATH}")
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
        self.assertEqual(found, [], f"Found deprecated symbols: {found}")

    def test_scene_classes_defined_and_inherit_three_d(self):
        tree = self._get_ast()
        classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        expected = {
            "BaseSpectralRayleighCholeskyScene",
            "Act1SkewedVsOrthogonal",
            "Act2QuadraticForms3D",
            "Act3RayleighCourantFischer",
            "Act4CholeskyAndJitter",
            "SpectralRayleighCholeskyScene",
        }
        self.assertTrue(expected.issubset(classes.keys()), f"Missing classes: {expected - set(classes.keys())}")
        base_cls = classes["BaseSpectralRayleighCholeskyScene"]
        base_names = [b.id for b in base_cls.bases if isinstance(b, ast.Name)]
        self.assertIn("ThreeDScene", base_names)

    def test_required_hud_fixed_in_frame_and_right_angle(self):
        tree = self._get_ast()
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertIn("make_hud_panel", {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)})
        self.assertIn("RightAngle", names)
        self.assertIn("add_fixed_in_frame_mobjects", attrs)
        self.assertIn("remove_fixed_in_frame_mobjects", attrs)
        self.assertIn("set_color_by_tex", attrs)

    def test_no_ambient_rotation_or_forbidden_calls(self):
        tree = self._get_ast()
        forbidden_calls = {"eval", "exec"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, forbidden_calls)
        src = self.SCENE_PATH.read_text(encoding="utf-8")
        # Ensure ambient rotation is never left active across wait()
        self.assertNotIn("begin_ambient_camera_rotation", src)

    def test_semantic_colors_and_constants_declared(self):
        tree = self._get_ast()
        assigned = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and isinstance(node.value, ast.Constant):
                        assigned[t.id] = node.value.value
        expected_colors = {
            "I_HAT_COLOR": "#83C167",
            "J_HAT_COLOR": "#FC6255",
            "K_HAT_COLOR": "#58C4DD",
            "VEC_COLOR": "#FFFF00",
            "SUBSPACE_COLOR": "#29ABCA",
            "ERROR_COLOR": "#FF862F",
            "AREA_COLOR": "#9A72AC",
        }
        for k, v in expected_colors.items():
            self.assertEqual(assigned.get(k), v, f"Color mismatch for {k}")


if __name__ == "__main__":
    unittest.main()
