#!/usr/bin/env python3
r"""
Sprint 15 E2E Invariant Test Suite: Least Squares, Ridge Regularization & Constrained KKT
==========================================================================================
Curriculum: Linear Algebra (Geometric Foundations & AI/Systems Invariants)
References:
    - Boyd & Vandenberghe, VMLS Ch. 12-16 (Least Squares, Ridge, Stacked QR, KKT)
    - Murphy, PML §7.7.3 (Ridge Regression & SVD Spectral Filter Factors)
    - GATE DA PYQs (Projection Matrix, Hat Matrix Trace, Normal Equations)

Architecture:
    5-Tier Test Suite (80 test methods, 0 skipped):
    - Tier 1: Feature Coverage (25 tests) — OLS orthogonal projection, Ridge 3-solver equivalence,
      SVD spectral filter properties, KKT block system optimality, Stacked QR conditioning.
    - Tier 2: Boundary & Corner Cases (25 tests) — Rank-deficient/underdetermined systems,
      lambda -> 0+ pinv limit, lambda -> inf zero limit, collinear constraints, zero target y=0.
    - Tier 3: Cross-Feature Combinations (12 tests) — Ridge Pareto monotonicity, Constrained Ridge KKT,
      Woodbury identity for n >> m, Cross-validation / Hat matrix leverage & GCV.
    - Tier 4: Real-World ML & GATE CS/DA Scenarios (10 tests) — Adversarial degree-10 Vandermonde
      stacked-QR vs Normal Equations accuracy collapse, GATE hat-matrix trace/idempotence/zero-sum,
      intercept-unpenalized Ridge, Markowitz sum-to-1 KKT.
    - Tier 5: Static AST & Syntax Integrity (8 tests) — Parses Sprint 15 scene script resolving
      repo root via Path(__file__).resolve().parents[1].

Execution:
    /home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint15_invariants.py -v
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
def vandermonde(t: np.ndarray, degree: int) -> np.ndarray:
    return np.column_stack([t**k for k in range(degree + 1)])


def ridge_normal(A: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    n = A.shape[1]
    return np.linalg.solve(A.T @ A + lam * np.eye(n), A.T @ y)


def ridge_svd(A: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    coeffs = (s / (s**2 + lam)) * (U.T @ y)
    return Vt.T @ coeffs


def ridge_stacked_qr(A: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    n = A.shape[1]
    A_stk = np.vstack([A, math.sqrt(lam) * np.eye(n)])
    y_stk = np.concatenate([y, np.zeros(n)])
    Q, R = np.linalg.qr(A_stk, mode="reduced")
    return np.linalg.solve(R, Q.T @ y_stk)


def solve_kkt(A: np.ndarray, y: np.ndarray, C: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = C.shape[0]
    n = A.shape[1]
    K = np.block([[2.0 * A.T @ A, C.T], [C, np.zeros((p, p))]])
    rhs = np.concatenate([2.0 * A.T @ y, d])
    sol = np.linalg.solve(K, rhs)
    return sol[:n], sol[n:]


# =============================================================================
# TIER 1: FEATURE COVERAGE (25 TESTS)
# =============================================================================

class TestTier1OLSProjection(unittest.TestCase):
    """Tier 1.1: Ordinary Least Squares Orthogonal Projection Invariants."""

    def setUp(self):
        rng = np.random.default_rng(1501)
        self.t = np.linspace(-1.0, 1.0, 12)
        self.A = vandermonde(self.t, 3)
        self.y = 1.5 / (1.0 + 16.0 * self.t**2) - 0.35 + rng.normal(0.0, 0.14, size=12)
        Q, R = np.linalg.qr(self.A, mode="reduced")
        self.w = np.linalg.solve(R, Q.T @ self.y)
        self.r = self.y - self.A @ self.w

    def test_normal_equations_residual_orthogonality(self):
        np.testing.assert_allclose(self.A.T @ self.r, np.zeros(4), atol=1e-13)

    def test_pythagorean_norm_decomposition(self):
        lhs = float(np.dot(self.y, self.y))
        rhs = float(np.dot(self.A @ self.w, self.A @ self.w) + np.dot(self.r, self.r))
        self.assertAlmostEqual(lhs, rhs, places=12)

    def test_hat_matrix_symmetric_and_idempotent(self):
        H = self.A @ np.linalg.inv(self.A.T @ self.A) @ self.A.T
        np.testing.assert_allclose(H, H.T, atol=1e-13)
        np.testing.assert_allclose(H @ H, H, atol=1e-13)

    def test_hat_matrix_trace_equals_rank(self):
        H = self.A @ np.linalg.inv(self.A.T @ self.A) @ self.A.T
        self.assertAlmostEqual(float(np.trace(H)), 4.0, places=12)

    def test_strict_optimality_over_perturbations(self):
        rng = np.random.default_rng(1502)
        opt_loss = float(np.sum(self.r**2))
        for _ in range(10):
            dw = rng.normal(0.0, 0.25, size=4)
            loss_p = float(np.sum((self.A @ (self.w + dw) - self.y) ** 2))
            expected_excess = float(np.sum((self.A @ dw) ** 2))
            self.assertAlmostEqual(loss_p - opt_loss, expected_excess, places=12)


class TestTier1RidgeThreeSolvers(unittest.TestCase):
    """Tier 1.2: Equivalence of 3 Ridge Solvers (Normal, SVD Filter, Stacked QR) < 1e-11."""

    def setUp(self):
        rng = np.random.default_rng(1503)
        self.t = np.linspace(-1.0, 1.0, 12)
        self.A = vandermonde(self.t, 6)
        self.y = np.sin(2.0 * self.t) + rng.normal(0.0, 0.1, size=12)

    def test_three_solvers_agree_small_lambda(self):
        lam = 1e-4
        w_n = ridge_normal(self.A, self.y, lam)
        w_s = ridge_svd(self.A, self.y, lam)
        w_q = ridge_stacked_qr(self.A, self.y, lam)
        np.testing.assert_allclose(w_n, w_s, atol=1e-11)
        np.testing.assert_allclose(w_s, w_q, atol=1e-11)
        np.testing.assert_allclose(w_n, w_q, atol=1e-11)

    def test_three_solvers_agree_moderate_lambda(self):
        lam = 0.05
        w_n = ridge_normal(self.A, self.y, lam)
        w_s = ridge_svd(self.A, self.y, lam)
        w_q = ridge_stacked_qr(self.A, self.y, lam)
        np.testing.assert_allclose(w_n, w_s, atol=1e-12)
        np.testing.assert_allclose(w_s, w_q, atol=1e-12)

    def test_three_solvers_agree_large_lambda(self):
        lam = 100.0
        w_n = ridge_normal(self.A, self.y, lam)
        w_s = ridge_svd(self.A, self.y, lam)
        w_q = ridge_stacked_qr(self.A, self.y, lam)
        np.testing.assert_allclose(w_n, w_s, atol=1e-12)
        np.testing.assert_allclose(w_s, w_q, atol=1e-12)

    def test_three_solvers_agree_rectangular_tall_random(self):
        rng = np.random.default_rng(1504)
        A_r = rng.normal(size=(40, 12))
        y_r = rng.normal(size=40)
        for lam in (1e-5, 1e-2, 3.5):
            w_n = ridge_normal(A_r, y_r, lam)
            w_s = ridge_svd(A_r, y_r, lam)
            w_q = ridge_stacked_qr(A_r, y_r, lam)
            np.testing.assert_allclose(w_n, w_s, atol=1e-11)
            np.testing.assert_allclose(w_s, w_q, atol=1e-11)

    def test_ridge_stationarity_gradient_zero(self):
        lam = 0.25
        w = ridge_stacked_qr(self.A, self.y, lam)
        grad = 2.0 * self.A.T @ (self.A @ w - self.y) + 2.0 * lam * w
        np.testing.assert_allclose(grad, np.zeros_like(w), atol=1e-12)


class TestTier1SVDSpectralFilter(unittest.TestCase):
    """Tier 1.3: SVD Spectral Filter Factors & Effective Degrees of Freedom."""

    def setUp(self):
        t = np.linspace(-1.0, 1.0, 12)
        self.A = vandermonde(t, 9)
        self.U, self.s, self.Vt = np.linalg.svd(self.A, full_matrices=False)

    def test_filter_factors_strictly_bounded_0_1(self):
        for lam in (1e-6, 1e-2, 1.0, 100.0):
            phis = (self.s**2) / (self.s**2 + lam)
            self.assertTrue(np.all(phis > 0.0))
            self.assertTrue(np.all(phis < 1.0))

    def test_filter_factors_monotone_with_singular_values(self):
        lam = 0.05
        phis = (self.s**2) / (self.s**2 + lam)
        # s is sorted descending, so phis must be non-increasing
        self.assertTrue(np.all(np.diff(phis) <= 1e-15))

    def test_effective_dof_equals_hat_matrix_trace(self):
        lam = 0.1
        H_lam = self.A @ np.linalg.inv(self.A.T @ self.A + lam * np.eye(10)) @ self.A.T
        phis = (self.s**2) / (self.s**2 + lam)
        self.assertAlmostEqual(float(np.trace(H_lam)), float(np.sum(phis)), places=11)

    def test_hat_matrix_eigenvalues_equal_filter_factors(self):
        lam = 0.08
        H_lam = self.A @ np.linalg.inv(self.A.T @ self.A + lam * np.eye(10)) @ self.A.T
        eigs = np.sort(np.linalg.eigvalsh(H_lam))[::-1]
        phis = (self.s**2) / (self.s**2 + lam)
        np.testing.assert_allclose(eigs[:10], phis, atol=1e-11)
        np.testing.assert_allclose(eigs[10:], np.zeros(2), atol=1e-12)

    def test_ridge_improves_condition_number_strictly(self):
        lam = 0.01
        A_stk = np.vstack([self.A, math.sqrt(lam) * np.eye(10)])
        cond_orig = float(np.linalg.cond(self.A))
        cond_ridge = float(np.linalg.cond(A_stk))
        expected = math.sqrt((self.s[0] ** 2 + lam) / (self.s[-1] ** 2 + lam))
        self.assertAlmostEqual(cond_ridge, expected, places=10)
        self.assertLess(cond_ridge, cond_orig)


class TestTier1KKTConstrainedLS(unittest.TestCase):
    """Tier 1.4: Constrained Least Squares & KKT Saddle-Point System."""

    def setUp(self):
        self.A = np.array([[1.4, 0.5], [0.2, 1.1], [0.8, -0.6]], dtype=float)
        self.y = np.array([2.2, 1.7, 0.2], dtype=float)
        self.C = np.array([[1.0, 1.15]], dtype=float)
        self.d = np.array([0.85], dtype=float)
        self.w_star, self.nu_star = solve_kkt(self.A, self.y, self.C, self.d)

    def test_primal_feasibility_exact(self):
        np.testing.assert_allclose(self.C @ self.w_star, self.d, atol=1e-14)

    def test_dual_stationarity_grad_aligned_with_C_transpose(self):
        grad_f = 2.0 * self.A.T @ (self.A @ self.w_star - self.y)
        np.testing.assert_allclose(grad_f + self.C.T @ self.nu_star, np.zeros(2), atol=1e-13)

    def test_gradient_orthogonal_to_nullspace_of_C(self):
        grad_f = 2.0 * self.A.T @ (self.A @ self.w_star - self.y)
        tangent = np.array([-self.C[0, 1], self.C[0, 0]], dtype=float)
        self.assertAlmostEqual(float(np.dot(grad_f, tangent)), 0.0, places=13)

    def test_kkt_beats_all_feasible_perturbations(self):
        f_star = float(np.sum((self.A @ self.w_star - self.y) ** 2))
        tangent = np.array([-self.C[0, 1], self.C[0, 0]], dtype=float)
        for alpha in (-1.5, -0.2, 0.3, 2.0):
            w_cand = self.w_star + alpha * tangent
            np.testing.assert_allclose(self.C @ w_cand, self.d, atol=1e-14)
            f_cand = float(np.sum((self.A @ w_cand - self.y) ** 2))
            self.assertGreater(f_cand, f_star)

    def test_kkt_matrix_indefinite_saddle_inertia(self):
        K = np.block([[2.0 * self.A.T @ self.A, self.C.T], [self.C, np.zeros((1, 1))]])
        eigs = np.linalg.eigvalsh(K)
        # n=2 positive eigenvalues, p=1 negative eigenvalue
        self.assertEqual(int(np.sum(eigs > 0.0)), 2)
        self.assertEqual(int(np.sum(eigs < 0.0)), 1)


class TestTier1StackedQRAndOrthogonal(unittest.TestCase):
    """Tier 1.5: Stacked-Matrix QR Identity & Subspace Geometry."""

    def test_stacked_qr_objective_exact_identity(self):
        rng = np.random.default_rng(1505)
        A = rng.normal(size=(15, 5))
        y = rng.normal(size=15)
        w = rng.normal(size=5)
        lam = 0.7
        A_stk = np.vstack([A, math.sqrt(lam) * np.eye(5)])
        y_stk = np.concatenate([y, np.zeros(5)])
        lhs = float(np.sum((A_stk @ w - y_stk) ** 2))
        rhs = float(np.sum((A @ w - y) ** 2) + lam * np.sum(w**2))
        self.assertAlmostEqual(lhs, rhs, places=12)

    def test_stacked_matrix_r_factor_matches_cholesky(self):
        rng = np.random.default_rng(1506)
        A = rng.normal(size=(20, 6))
        lam = 0.3
        A_stk = np.vstack([A, math.sqrt(lam) * np.eye(6)])
        _, R = np.linalg.qr(A_stk, mode="reduced")
        G = A.T @ A + lam * np.eye(6)
        np.testing.assert_allclose(R.T @ R, G, atol=1e-12)

    def test_multi_constraint_kkt_3d_to_2d(self):
        rng = np.random.default_rng(1507)
        A = rng.normal(size=(10, 4))
        y = rng.normal(size=10)
        C = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, -1.0, 2.0]])
        d = np.array([1.0, -0.5])
        w_star, nu_star = solve_kkt(A, y, C, d)
        np.testing.assert_allclose(C @ w_star, d, atol=1e-13)
        np.testing.assert_allclose(2.0 * A.T @ (A @ w_star - y) + C.T @ nu_star, np.zeros(4), atol=1e-12)

    def test_minimum_norm_consistent_system_via_kkt(self):
        # min ||w||^2 s.t. Cw = d is KKT with A = I, y = 0
        C = np.array([[1.0, 2.0, -1.0], [0.0, 1.0, 1.0]])
        d = np.array([3.0, 1.0])
        w_kkt, _ = solve_kkt(np.eye(3), np.zeros(3), C, d)
        w_pinv = C.T @ np.linalg.solve(C @ C.T, d)
        np.testing.assert_allclose(w_kkt, w_pinv, atol=1e-13)

    def test_unconstrained_optimum_satisfies_constraint_zero_multiplier(self):
        A = np.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0]])
        y = np.array([2.0, 3.0, 2.0])  # w_ls = [1, 1]
        C = np.array([[1.0, 1.0]])
        d = np.array([2.0])  # C @ [1, 1] == 2
        w_star, nu_star = solve_kkt(A, y, C, d)
        np.testing.assert_allclose(w_star, np.array([1.0, 1.0]), atol=1e-13)
        np.testing.assert_allclose(nu_star, np.array([0.0]), atol=1e-13)


# =============================================================================
# TIER 2: BOUNDARY & CORNER CASES (25 TESTS)
# =============================================================================

class TestTier2RidgeLimitsAndDegenerate(unittest.TestCase):
    """Tier 2.1: Ridge Asymptotic Limits & Rank-Deficient Systems."""

    def test_ridge_zero_target_gives_zero_weights(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y = np.zeros(3)
        for lam in (1e-6, 1.0, 1e4):
            np.testing.assert_allclose(ridge_stacked_qr(A, y, lam), np.zeros(2), atol=1e-15)

    def test_ridge_lambda_to_zero_converges_to_pinv_for_rank_deficient(self):
        A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]])  # rank 2 < 3
        y = np.array([1.0, 2.1, 0.5])
        w_pinv = np.linalg.pinv(A) @ y
        w_ridge = ridge_svd(A, y, 1e-8)
        np.testing.assert_allclose(w_ridge, w_pinv, atol=1e-7)

    def test_ridge_lambda_to_infinity_converges_to_zero(self):
        rng = np.random.default_rng(1508)
        A = rng.normal(size=(10, 4))
        y = rng.normal(size=10)
        w_big = ridge_svd(A, y, 1e12)
        self.assertLess(float(np.linalg.norm(w_big)), 1e-10)

    def test_ridge_overparameterized_fat_matrix_unique(self):
        rng = np.random.default_rng(1509)
        A = rng.normal(size=(4, 15))  # n >> m
        y = rng.normal(size=4)
        lam = 0.01
        w_n = ridge_normal(A, y, lam)
        w_s = ridge_svd(A, y, lam)
        w_q = ridge_stacked_qr(A, y, lam)
        np.testing.assert_allclose(w_n, w_s, atol=1e-12)
        np.testing.assert_allclose(w_s, w_q, atol=1e-12)

    def test_zero_design_matrix_gives_zero_ridge_solution(self):
        A = np.zeros((5, 3))
        y = np.array([1.0, -2.0, 3.0, 0.5, -0.5])
        w_s = ridge_svd(A, y, 0.5)
        w_q = ridge_stacked_qr(A, y, 0.5)
        np.testing.assert_allclose(w_s, np.zeros(3), atol=1e-15)
        np.testing.assert_allclose(w_q, np.zeros(3), atol=1e-15)


class TestTier2KKTEdgeCases(unittest.TestCase):
    """Tier 2.2: KKT Boundary Cases (Square Full-Rank Constraint, Rank-Deficient A, Singular C)."""

    def test_square_invertible_constraint_locks_solution(self):
        A = np.array([[2.0, 1.0], [1.0, 3.0], [0.5, -0.5]])
        y = np.array([1.0, 2.0, 0.0])
        C = np.array([[1.0, 2.0], [3.0, -1.0]])  # 2 constraints in R^2
        d = np.array([5.0, 1.0])
        w_star, _ = solve_kkt(A, y, C, d)
        np.testing.assert_allclose(w_star, np.linalg.solve(C, d), atol=1e-14)

    def test_zero_constraint_rhs_homogeneous_subspace(self):
        A = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        y = np.array([3.0, 2.0, 1.0])
        C = np.array([[1.0, -1.0]])
        d = np.array([0.0])
        w_star, _ = solve_kkt(A, y, C, d)
        self.assertAlmostEqual(w_star[0], w_star[1], places=14)

    def test_rank_deficient_A_invertible_kkt_when_intersection_trivial(self):
        # N(A) = span([1, -1]), N(C) = span([1, 1]) -> N(A) cap N(C) = {0}
        A = np.array([[1.0, 1.0], [2.0, 2.0]])
        y = np.array([2.0, 4.0])
        C = np.array([[1.0, -1.0]])
        d = np.array([0.0])
        w_star, nu_star = solve_kkt(A, y, C, d)
        np.testing.assert_allclose(w_star, np.array([1.0, 1.0]), atol=1e-13)
        np.testing.assert_allclose(nu_star, np.array([0.0]), atol=1e-13)

    def test_dependent_constraints_make_kkt_singular(self):
        A = np.eye(3)
        C = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
        K = np.block([[2.0 * A.T @ A, C.T], [C, np.zeros((2, 2))]])
        self.assertLess(np.linalg.matrix_rank(K), 5)

    def test_common_nullspace_makes_kkt_singular(self):
        # A = [[1, 1]], C = [[1, 1]] -> shared nullspace [1, -1]^T
        A = np.array([[1.0, 1.0]])
        C = np.array([[1.0, 1.0]])
        K = np.block([[2.0 * A.T @ A, C.T], [C, np.zeros((1, 1))]])
        self.assertLess(np.linalg.matrix_rank(K), 3)


class TestTier2VandermondeInterpolationAndScaling(unittest.TestCase):
    """Tier 2.3: Exact Polynomial Interpolation, Scaling Equivariance & Outliers."""

    def test_exact_interpolation_when_degree_equals_n_minus_1(self):
        t = np.linspace(-1.0, 1.0, 6)
        y = np.array([1.0, -0.5, 2.0, 0.3, -1.2, 0.8])
        A = vandermonde(t, 5)
        w = np.linalg.solve(A, y)
        np.testing.assert_allclose(A @ w, y, atol=1e-13)

    def test_y_scaling_linearity_of_ols_and_ridge(self):
        rng = np.random.default_rng(1510)
        A = rng.normal(size=(15, 4))
        y = rng.normal(size=15)
        alpha = -3.7
        w1 = ridge_stacked_qr(A, y, 0.2)
        w2 = ridge_stacked_qr(A, alpha * y, 0.2)
        np.testing.assert_allclose(w2, alpha * w1, atol=1e-13)

    def test_row_permutation_invariance(self):
        rng = np.random.default_rng(1511)
        A = rng.normal(size=(12, 4))
        y = rng.normal(size=12)
        perm = rng.permutation(12)
        w1 = ridge_stacked_qr(A, y, 0.1)
        w2 = ridge_stacked_qr(A[perm], y[perm], 0.1)
        np.testing.assert_allclose(w1, w2, atol=1e-13)

    def test_orthogonal_left_multiplication_invariance(self):
        rng = np.random.default_rng(1512)
        A = rng.normal(size=(10, 4))
        y = rng.normal(size=10)
        Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
        w1 = ridge_stacked_qr(A, y, 0.15)
        w2 = ridge_stacked_qr(Q @ A, Q @ y, 0.15)
        np.testing.assert_allclose(w1, w2, atol=1e-13)

    def test_orthogonal_right_rotation_equivariance_ridge(self):
        rng = np.random.default_rng(1513)
        A = rng.normal(size=(12, 4))
        y = rng.normal(size=12)
        U, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        w1 = ridge_stacked_qr(A, y, 0.3)
        w2 = ridge_stacked_qr(A @ U, y, 0.3)
        np.testing.assert_allclose(U @ w2, w1, atol=1e-13)


class TestTier2DuplicateColumnsAndExtremeScale(unittest.TestCase):
    """Tier 2.4: Duplicate Features, Extreme Lambda & Scale Sensitivity."""

    def test_duplicate_columns_split_weight_equally_under_ridge(self):
        rng = np.random.default_rng(1514)
        x = rng.normal(size=(20, 1))
        A = np.hstack([x, x])
        y = 3.0 * x.ravel() + rng.normal(0.0, 0.1, size=20)
        w = ridge_stacked_qr(A, y, 0.05)
        self.assertAlmostEqual(w[0], w[1], places=12)

    def test_extreme_feature_scaling_changes_ridge_weights_non_proportionally(self):
        A = np.array([[1.0, 1.0], [2.0, -1.0], [-1.0, 2.0], [0.5, 0.5]])
        y = np.array([2.0, 1.0, 1.0, 1.0])
        w_unscaled = ridge_stacked_qr(A, y, 1.0)
        S = np.diag([1.0, 100.0])
        w_scaled = ridge_stacked_qr(A @ S, y, 1.0)
        # Unlike OLS, Ridge is NOT scale equivariant
        self.assertFalse(np.allclose(S @ w_scaled, w_unscaled, atol=1e-2))

    def test_constant_design_column_and_ridge(self):
        A = np.ones((10, 1))
        y = np.arange(10, dtype=float)
        w = ridge_stacked_qr(A, y, 2.0)
        expected = np.sum(y) / (10.0 + 2.0)
        self.assertAlmostEqual(float(w[0]), expected, places=14)

    def test_single_sample_ridge_rank1_closed_form(self):
        a = np.array([[2.0, -1.0, 2.0]])  # ||a||^2 = 9
        y = np.array([5.0])
        lam = 1.0
        w = ridge_stacked_qr(a, y, lam)
        expected = (a.ravel() * y[0]) / (9.0 + lam)
        np.testing.assert_allclose(w, expected, atol=1e-14)

    def test_tiny_lambda_below_machine_eps_on_well_conditioned_matches_ols(self):
        rng = np.random.default_rng(1515)
        A = rng.normal(size=(15, 4))
        y = rng.normal(size=15)
        w_ols, *_ = np.linalg.lstsq(A, y, rcond=None)
        w_qr = ridge_stacked_qr(A, y, 1e-16)
        np.testing.assert_allclose(w_qr, w_ols, atol=1e-13)


class TestTier2DataIntegrityAndBounds(unittest.TestCase):
    """Tier 2.5: Projection Residual Bounds & Contraction Properties."""

    def test_ols_projection_is_contraction(self):
        rng = np.random.default_rng(1516)
        A = rng.normal(size=(12, 4))
        y = rng.normal(size=12)
        w, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.assertLessEqual(float(np.linalg.norm(A @ w)), float(np.linalg.norm(y)) + 1e-13)

    def test_ridge_prediction_strictly_shorter_than_ols(self):
        rng = np.random.default_rng(1517)
        A = rng.normal(size=(12, 4))
        y = rng.normal(size=12)
        w_ols, *_ = np.linalg.lstsq(A, y, rcond=None)
        w_r = ridge_stacked_qr(A, y, 0.5)
        self.assertLess(float(np.linalg.norm(A @ w_r)), float(np.linalg.norm(A @ w_ols)))

    def test_ridge_weight_norm_strictly_smaller_than_ols(self):
        rng = np.random.default_rng(1518)
        A = rng.normal(size=(12, 4))
        y = rng.normal(size=12)
        w_ols, *_ = np.linalg.lstsq(A, y, rcond=None)
        w_r = ridge_stacked_qr(A, y, 0.5)
        self.assertLess(float(np.linalg.norm(w_r)), float(np.linalg.norm(w_ols)))

    def test_kkt_constrained_residual_geq_unconstrained(self):
        A = np.array([[1.4, 0.5], [0.2, 1.1], [0.8, -0.6]])
        y = np.array([2.2, 1.7, 0.2])
        C = np.array([[1.0, 1.15]])
        d = np.array([0.85])
        w_ls, *_ = np.linalg.lstsq(A, y, rcond=None)
        w_kkt, _ = solve_kkt(A, y, C, d)
        res_ls = float(np.sum((A @ w_ls - y) ** 2))
        res_kkt = float(np.sum((A @ w_kkt - y) ** 2))
        self.assertGreater(res_kkt, res_ls)

    def test_ridge_regularized_cost_minimizer_global(self):
        rng = np.random.default_rng(1519)
        A = rng.normal(size=(10, 4))
        y = rng.normal(size=10)
        lam = 0.4
        w_opt = ridge_stacked_qr(A, y, lam)
        j_opt = float(np.sum((A @ w_opt - y) ** 2) + lam * np.sum(w_opt**2))
        for _ in range(5):
            w_other = w_opt + rng.normal(0.0, 0.2, size=4)
            j_other = float(np.sum((A @ w_other - y) ** 2) + lam * np.sum(w_other**2))
            self.assertGreater(j_other, j_opt)


# =============================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS (12 TESTS)
# =============================================================================

class TestTier3CrossFeatures(unittest.TestCase):
    """Tier 3: Pareto Monotonicity, Woodbury Dual, Constrained Ridge KKT & LOOCV."""

    def test_ridge_pareto_monotonicity_across_sweep(self):
        t = np.linspace(-1.0, 1.0, 12)
        A = vandermonde(t, 9)
        rng = np.random.default_rng(42)
        y = 1.5 / (1.0 + 16.0 * t**2) - 0.35 + rng.normal(0.0, 0.14, size=12)
        lams = np.logspace(-6.0, 2.0, 40)
        res_vals = []
        wn_vals = []
        for lam in lams:
            w = ridge_svd(A, y, float(lam))
            res_vals.append(float(np.sum((A @ w - y) ** 2)))
            wn_vals.append(float(np.sum(w**2)))
        self.assertTrue(np.all(np.diff(res_vals) > 0.0))
        self.assertTrue(np.all(np.diff(wn_vals) < 0.0))

    def test_woodbury_dual_ridge_kernel_equivalence_n_gt_m(self):
        rng = np.random.default_rng(1520)
        A = rng.normal(size=(15, 200))  # n >> m
        y = rng.normal(size=15)
        lam = 0.5
        w_primal = ridge_stacked_qr(A, y, lam)
        # Dual: w = A^T (A A^T + lam I_m)^-1 y
        w_dual = A.T @ np.linalg.solve(A @ A.T + lam * np.eye(15), y)
        np.testing.assert_allclose(w_dual, w_primal, atol=1e-12)

    def test_constrained_ridge_kkt_matches_stacked_kkt(self):
        rng = np.random.default_rng(1521)
        A = rng.normal(size=(8, 4))
        y = rng.normal(size=8)
        C = np.array([[1.0, 0.5, -0.5, 1.0]])
        d = np.array([1.2])
        lam = 0.4
        # Solve min ||Aw-y||^2 + lam||w||^2 s.t. Cw=d via KKT with stacked A
        A_stk = np.vstack([A, math.sqrt(lam) * np.eye(4)])
        y_stk = np.concatenate([y, np.zeros(4)])
        w_stk_kkt, nu1 = solve_kkt(A_stk, y_stk, C, d)
        # Direct KKT with (A^T A + lam I)
        K = np.block([[2.0 * (A.T @ A + lam * np.eye(4)), C.T], [C, np.zeros((1, 1))]])
        sol = np.linalg.solve(K, np.concatenate([2.0 * A.T @ y, d]))
        np.testing.assert_allclose(w_stk_kkt, sol[:4], atol=1e-13)
        np.testing.assert_allclose(nu1, sol[4:], atol=1e-13)

    def test_kkt_sensitivity_lagrange_multiplier_derivative(self):
        A = np.array([[1.4, 0.5], [0.2, 1.1], [0.8, -0.6]])
        y = np.array([2.2, 1.7, 0.2])
        C = np.array([[1.0, 1.15]])
        d0 = np.array([0.85])
        eps = 1e-6
        w0, nu0 = solve_kkt(A, y, C, d0)
        wp, _ = solve_kkt(A, y, C, d0 + eps)
        wm, _ = solve_kkt(A, y, C, d0 - eps)
        fp = float(np.sum((A @ wp - y) ** 2))
        fm = float(np.sum((A @ wm - y) ** 2))
        df_dd = (fp - fm) / (2.0 * eps)
        # Stationarity: L(w, nu) = f(w) + nu^T(Cw - d) -> d f* / d d = -nu*
        self.assertAlmostEqual(df_dd, -float(nu0[0]), places=7)

    def test_loocv_hat_diagonal_shortcut_exact(self):
        rng = np.random.default_rng(1522)
        A = rng.normal(size=(10, 3))
        y = rng.normal(size=10)
        lam = 0.2
        H = A @ np.linalg.inv(A.T @ A + lam * np.eye(3)) @ A.T
        y_hat = H @ y
        shortcut_preds = (y - y_hat) / (1.0 - np.diag(H))
        brute_preds = []
        for i in range(10):
            mask = np.arange(10) != i
            w_i = ridge_stacked_qr(A[mask], y[mask], lam)
            brute_preds.append(float(y[i] - A[i] @ w_i))
        np.testing.assert_allclose(shortcut_preds, np.array(brute_preds), atol=1e-12)

    def test_tikhonov_general_penalty_stacked_qr(self):
        rng = np.random.default_rng(1523)
        A = rng.normal(size=(15, 5))
        y = rng.normal(size=15)
        L = np.diff(np.eye(5), axis=0)  # smoothness penalty ||L w||_2^2
        w_ne = np.linalg.solve(A.T @ A + L.T @ L, A.T @ y)
        A_stk = np.vstack([A, L])
        y_stk = np.concatenate([y, np.zeros(L.shape[0])])
        Q, R = np.linalg.qr(A_stk, mode="reduced")
        w_qr = np.linalg.solve(R, Q.T @ y_stk)
        np.testing.assert_allclose(w_qr, w_ne, atol=1e-12)

    def test_ridge_map_gaussian_prior_posterior_mean(self):
        rng = np.random.default_rng(1524)
        X = rng.normal(size=(20, 4))
        y = rng.normal(size=20)
        sigma2, tau2 = 0.25, 2.0
        lam = sigma2 / tau2
        Sigma_post = np.linalg.inv((1.0 / sigma2) * X.T @ X + (1.0 / tau2) * np.eye(4))
        mu_post = (1.0 / sigma2) * Sigma_post @ X.T @ y
        w_ridge = ridge_stacked_qr(X, y, lam)
        np.testing.assert_allclose(mu_post, w_ridge, atol=1e-13)

    def test_kkt_schur_complement_formula_matches_block_solve(self):
        A = np.array([[1.4, 0.5], [0.2, 1.1], [0.8, -0.6]])
        y = np.array([2.2, 1.7, 0.2])
        C = np.array([[1.0, 1.15]])
        d = np.array([0.85])
        w_ls = np.linalg.solve(A.T @ A, A.T @ y)
        H_inv = np.linalg.inv(2.0 * A.T @ A)
        nu_schur = np.linalg.solve(C @ H_inv @ C.T, C @ w_ls - d)
        w_schur = w_ls - H_inv @ C.T @ nu_schur
        w_blk, nu_blk = solve_kkt(A, y, C, d)
        np.testing.assert_allclose(w_schur, w_blk, atol=1e-13)
        np.testing.assert_allclose(nu_schur, nu_blk, atol=1e-13)

    def test_weighted_least_squares_equivalence_to_row_scaling(self):
        rng = np.random.default_rng(1525)
        A = rng.normal(size=(12, 3))
        y = rng.normal(size=12)
        weights = rng.uniform(0.5, 3.0, size=12)
        W_sqrt = np.diag(np.sqrt(weights))
        w_wls = np.linalg.solve(A.T @ np.diag(weights) @ A, A.T @ np.diag(weights) @ y)
        Q, R = np.linalg.qr(W_sqrt @ A, mode="reduced")
        w_qr = np.linalg.solve(R, Q.T @ (W_sqrt @ y))
        np.testing.assert_allclose(w_qr, w_wls, atol=1e-13)

    def test_ols_projection_nested_subspaces_monotone_residual(self):
        t = np.linspace(-1.0, 1.0, 12)
        y = np.exp(t) + 0.1 * np.sin(5.0 * t)
        res_prev = float("inf")
        for deg in range(1, 8):
            A = vandermonde(t, deg)
            Q, R = np.linalg.qr(A, mode="reduced")
            w = np.linalg.solve(R, Q.T @ y)
            res = float(np.sum((A @ w - y) ** 2))
            self.assertLessEqual(res, res_prev + 1e-14)
            res_prev = res

    def test_ridge_svd_coefficients_decay_faster_than_ols(self):
        t = np.linspace(-1.0, 1.0, 12)
        A = vandermonde(t, 9)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        y = np.sin(3.0 * t)
        w_ols = Vt.T @ ((U.T @ y) / s)
        w_r = ridge_svd(A, y, 0.05)
        c_ols = np.abs(Vt @ w_ols)
        c_r = np.abs(Vt @ w_r)
        self.assertTrue(np.all(c_r <= c_ols + 1e-14))

    def test_iterative_refinement_or_cholesky_vs_stacked_qr_well_conditioned(self):
        rng = np.random.default_rng(1526)
        A = rng.normal(size=(25, 5))
        y = rng.normal(size=25)
        lam = 0.01
        L = np.linalg.cholesky(A.T @ A + lam * np.eye(5))
        w_chol = np.linalg.solve(L.T, np.linalg.solve(L, A.T @ y))
        w_qr = ridge_stacked_qr(A, y, lam)
        np.testing.assert_allclose(w_chol, w_qr, atol=1e-13)


# =============================================================================
# TIER 4: REAL-WORLD ML & GATE CS/DA SCENARIOS (10 TESTS)
# =============================================================================

class TestTier4MLAndGATEScenarios(unittest.TestCase):
    """Tier 4: Adversarial Vandermonde Conditioning & GATE DA/CS Scenarios."""

    def test_adversarial_degree10_vandermonde_stacked_qr_vs_normal_equations(self):
        t = np.linspace(0.5, 1.5, 25)
        A = vandermonde(t, 10)
        kappa_A = float(np.linalg.cond(A))
        self.assertGreater(kappa_A, 1e7)
        w_true = np.ones(11)
        y = A @ w_true
        lam = 1e-16

        w_ne = ridge_normal(A, y, lam)
        w_qr = ridge_stacked_qr(A, y, lam)

        rel_err_ne = float(np.linalg.norm(w_ne - w_true) / np.linalg.norm(w_true))
        rel_err_qr = float(np.linalg.norm(w_qr - w_true) / np.linalg.norm(w_true))
        # Normal equations lose > 14 digits (err > 100%); Stacked QR stays < 1e-6
        self.assertGreater(rel_err_ne, 1.0)
        self.assertLess(rel_err_qr, 1e-6)
        self.assertLess(rel_err_qr, 1e-6 * rel_err_ne)

    def test_adversarial_vandermonde_unit_interval_qr_beats_normal_eq_by_orders(self):
        t = np.linspace(0.0, 1.0, 25)
        A = vandermonde(t, 10)
        self.assertGreater(float(np.linalg.cond(A)), 1e7)
        w_true = np.ones(11)
        y = A @ w_true
        w_ne = ridge_normal(A, y, 1e-16)
        w_qr = ridge_stacked_qr(A, y, 1e-16)
        err_ne = float(np.linalg.norm(w_ne - w_true) / np.linalg.norm(w_true))
        err_qr = float(np.linalg.norm(w_qr - w_true) / np.linalg.norm(w_true))
        self.assertLess(err_qr, err_ne * 1e-4)

    def test_gate_intercept_included_residuals_sum_to_zero(self):
        rng = np.random.default_rng(1527)
        x = rng.normal(size=(30, 3))
        A = np.column_stack([np.ones(30), x])
        y = rng.normal(size=30)
        Q, R = np.linalg.qr(A, mode="reduced")
        w = np.linalg.solve(R, Q.T @ y)
        r = y - A @ w
        self.assertAlmostEqual(float(np.sum(r)), 0.0, places=12)
        self.assertAlmostEqual(float(np.mean(A @ w)), float(np.mean(y)), places=12)

    def test_gate_hat_matrix_eigenvalues_zero_or_one_and_leverage_bounds(self):
        rng = np.random.default_rng(1528)
        A = rng.normal(size=(20, 5))
        H = A @ np.linalg.inv(A.T @ A) @ A.T
        eigs = np.sort(np.linalg.eigvalsh(H))
        np.testing.assert_allclose(eigs[:15], np.zeros(15), atol=1e-12)
        np.testing.assert_allclose(eigs[15:], np.ones(5), atol=1e-12)
        h_diag = np.diag(H)
        self.assertTrue(np.all(h_diag >= -1e-14))
        self.assertTrue(np.all(h_diag <= 1.0 + 1e-14))

    def test_ml_unpenalized_intercept_centered_ridge_equivalence(self):
        rng = np.random.default_rng(1529)
        X = rng.normal(loc=5.0, scale=2.0, size=(25, 4))
        y = 10.0 + X @ np.array([1.5, -0.5, 0.2, 0.8]) + rng.normal(0.0, 0.2, size=25)
        lam = 0.5
        # Direct unpenalized intercept via penalty diag([0, lam, lam, lam, lam])
        A_aug = np.column_stack([np.ones(25), X])
        P = np.diag([0.0, lam, lam, lam, lam])
        w_aug = np.linalg.solve(A_aug.T @ A_aug + P, A_aug.T @ y)
        # Centered features Ridge
        Xc = X - X.mean(axis=0)
        yc = y - y.mean()
        w_c = ridge_stacked_qr(Xc, yc, lam)
        b0 = float(y.mean() - X.mean(axis=0) @ w_c)
        np.testing.assert_allclose(w_aug[1:], w_c, atol=1e-12)
        self.assertAlmostEqual(float(w_aug[0]), b0, places=12)

    def test_ml_markowitz_portfolio_kkt_budget_and_target_return(self):
        # min ||R_ret w - target||^2 (or risk w^T Sigma w) s.t. 1^T w = 1, mu^T w = rho
        rng = np.random.default_rng(1530)
        A = rng.normal(size=(40, 4))
        y = np.zeros(40)
        mu = np.array([0.05, 0.08, 0.12, 0.15])
        C = np.vstack([np.ones(4), mu])
        d = np.array([1.0, 0.10])
        w_star, _ = solve_kkt(A, y, C, d)
        np.testing.assert_allclose(C @ w_star, d, atol=1e-13)

    def test_ml_piecewise_spline_basis_constrained_continuity_kkt(self):
        # Fit two cubics joined continuously (value + slope) at t=0 via KKT
        t1 = np.linspace(-1.0, 0.0, 8)
        t2 = np.linspace(0.0, 1.0, 8)
        A1 = vandermonde(t1, 3)
        A2 = vandermonde(t2, 3)
        A_blk = np.block([[A1, np.zeros((8, 4))], [np.zeros((8, 4)), A2]])
        y_blk = np.concatenate([t1**2, t2**2 + 0.2 * t2])
        # Continuity at t=0: c0_L = c0_R and c1_L = c1_R
        C = np.array([
            [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
        ])
        d = np.zeros(2)
        w_star, _ = solve_kkt(A_blk, y_blk, C, d)
        self.assertAlmostEqual(w_star[0], w_star[4], places=13)
        self.assertAlmostEqual(w_star[1], w_star[5], places=13)

    def test_gate_r_squared_equals_cos_squared_angle_for_centered_ols(self):
        rng = np.random.default_rng(1531)
        X = rng.normal(size=(25, 3))
        Xc = X - X.mean(axis=0)
        y = Xc @ np.array([1.0, -2.0, 0.5]) + rng.normal(0.0, 0.5, size=25)
        yc = y - y.mean()
        w, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        y_hat = Xc @ w
        r2 = float(np.sum(y_hat**2) / np.sum(yc**2))
        cos2 = float((np.dot(y_hat, yc) / (np.linalg.norm(y_hat) * np.linalg.norm(yc))) ** 2)
        self.assertAlmostEqual(r2, cos2, places=13)

    def test_ml_double_descent_ridgeless_interpolator_norm_spike_at_p_equals_n(self):
        rng = np.random.default_rng(1532)
        m = 12
        X_full = rng.normal(size=(m, 25))
        y = rng.normal(size=m)
        norms = []
        for p in (6, 12, 24):
            w = ridge_svd(X_full[:, :p], y, 1e-10)
            norms.append(float(np.linalg.norm(w)))
        # Conditioning worst at interpolation threshold p == m
        self.assertGreater(norms[1], norms[0])
        self.assertGreater(norms[1], norms[2])

    def test_gate_projection_matrix_complement_norm_identity(self):
        rng = np.random.default_rng(1533)
        A = rng.normal(size=(15, 4))
        y = rng.normal(size=15)
        P = A @ np.linalg.inv(A.T @ A) @ A.T
        I_minus_P = np.eye(15) - P
        np.testing.assert_allclose(I_minus_P @ I_minus_P, I_minus_P, atol=1e-13)
        np.testing.assert_allclose(P @ I_minus_P, np.zeros((15, 15)), atol=1e-13)
        self.assertAlmostEqual(float(np.linalg.norm(P @ y) ** 2 + np.linalg.norm(I_minus_P @ y) ** 2), float(np.linalg.norm(y) ** 2), places=12)


# =============================================================================
# TIER 5: STATIC AST & SYNTAX INTEGRITY (8 TESTS)
# =============================================================================

class TestSprint15ASTAndSyntax(unittest.TestCase):
    """Tier 5: Static AST & ManimCE Contract Verification for Sprint 15."""

    REPO_ROOT = Path(__file__).resolve().parents[1]
    SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_15_least_squares_ridge" / "scene_least_squares_ridge.py"
    BRIEF_PATH = REPO_ROOT / "linear_algebra" / "sprint_15_least_squares_ridge" / "brief.md"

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

    def test_required_scene_classes_defined(self):
        tree = self._get_ast()
        class_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        expected = {
            "BaseLeastSquaresRidgeScene",
            "Act1DataFittingProjection",
            "Act2RidgeTradeoffSVD",
            "Act3ConstrainedKKT",
            "Act4VandermondeStackedQR",
            "LeastSquaresRidgeScene",
        }
        self.assertTrue(expected.issubset(class_names), f"Missing scene classes: {expected - class_names}")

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

    def test_hud_panel_right_angle_and_value_tracker_present(self):
        tree = self._get_ast()
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        defs = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertIn("make_hud_panel", defs)
        self.assertIn("RightAngle", names)
        self.assertIn("ValueTracker", names)
        self.assertIn("always_redraw", names)

    def test_set_color_by_tex_used_for_algebraic_morph(self):
        tree = self._get_ast()
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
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

    def test_sprint15_constants_and_solvers_declared(self):
        tree = self._get_ast()
        assigned = {
            t.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for t in node.targets
            if isinstance(t, ast.Name)
        }
        defs = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"T_DATA", "Y_DATA", "A_KKT", "C_KKT", "D_KKT", "T_VAND_ACT4", "COND_V10"}.issubset(assigned))
        self.assertTrue({"solve_ridge_svd", "solve_ridge_stacked_qr", "solve_kkt"}.issubset(defs))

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
