#!/usr/bin/env python3
r"""
Sprint 12 Invariant Test Suite: Dynamical Systems, Power Iteration & Cayley-Hamilton
====================================================================================
References:
    - Introduction to Applied Linear Algebra (VMLS Ch. 9)
    - Probabilistic Machine Learning (Murphy PML §7.4.6–7.4.7)
    - Mathematics for Machine Learning (MML §4.2) & Kreyszig (§8.2, §20.8)

Architecture (80 test items, 5 tiers, 0 skipped):
    - Tier 1: Feature Coverage (6 classes x 5 = 30 tests)
    - Tier 2: Boundary & Corner Cases (5 classes x 5 = 25 tests)
    - Tier 3: Cross-Feature Combinations (2 classes x 5 = 10 tests)
    - Tier 4: Real-World ML & GATE CS/DA Scenarios (2 classes x 5 = 10 tests)
    - Tier 5: Static AST & Syntax Integrity (5 tests, Path(__file__).resolve().parents[1])

Execution:
    /home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint12_invariants.py -v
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
def power_iteration(A: np.ndarray, b0: np.ndarray, steps: int) -> np.ndarray:
    b = b0.astype(float) / float(np.linalg.norm(b0))
    for _ in range(steps):
        nxt = A @ b
        norm = float(np.linalg.norm(nxt))
        if norm == 0.0:
            return b
        b = nxt / norm
    return b


def cayley_hamilton_2x2_power(A: np.ndarray, power: int) -> np.ndarray:
    """Compute A^power for 2x2 matrix using ONLY p(A) = A^2 - Tr(A)A + det(A)I = 0."""
    tr = float(np.trace(A))
    det = float(np.linalg.det(A))
    alpha, beta = 1.0, 0.0
    for _ in range(power):
        alpha, beta = -beta * det, alpha + beta * tr
    return alpha * np.eye(2) + beta * A


def build_diag_system(eigs: list[float], P: np.ndarray) -> np.ndarray:
    return P @ np.diag(eigs) @ np.linalg.inv(P)


# =============================================================================
# TIER 1: FEATURE COVERAGE (30 TESTS)
# =============================================================================

class TestTier1DiagonalizationPowers(unittest.TestCase):
    """Tier 1 Feature 1: A^t = P Lambda^t P^-1 for t = 1..20."""

    def setUp(self):
        self.P = np.array([[2.0, -1.0], [1.0, 3.0]], dtype=float)
        self.P_inv = np.linalg.inv(self.P)
        self.eigs = np.array([1.06, 0.35], dtype=float)
        self.A = self.P @ np.diag(self.eigs) @ self.P_inv

    def test_a_power_t_for_1_through_20(self):
        for t in range(1, 21):
            lhs = np.linalg.matrix_power(self.A, t)
            rhs = self.P @ np.diag(self.eigs ** t) @ self.P_inv
            np.testing.assert_allclose(lhs, rhs, atol=1e-12)

    def test_eigenlines_are_invariant_under_A_power_t(self):
        v1 = self.P[:, 0]
        v2 = self.P[:, 1]
        for t in (1, 5, 12, 20):
            At = np.linalg.matrix_power(self.A, t)
            np.testing.assert_allclose(At @ v1, (self.eigs[0] ** t) * v1, atol=1e-12)
            np.testing.assert_allclose(At @ v2, (self.eigs[1] ** t) * v2, atol=1e-12)

    def test_trajectory_dominance_alignment_at_t20(self):
        x0 = np.array([0.8, -1.2])
        x20 = np.linalg.matrix_power(self.A, 20) @ x0
        v1 = self.P[:, 0] / np.linalg.norm(self.P[:, 0])
        u20 = x20 / np.linalg.norm(x20)
        self.assertGreater(abs(float(np.dot(u20, v1))), 1.0 - 1e-10)

    def test_3x3_diagonalization_powers(self):
        rng = np.random.default_rng(1201)
        P = rng.normal(size=(3, 3))
        while abs(np.linalg.det(P)) < 0.3:
            P = rng.normal(size=(3, 3))
        eigs = np.array([1.1, -0.6, 0.25])
        A = build_diag_system(list(eigs), P)
        P_inv = np.linalg.inv(P)
        for t in (1, 5, 10, 15, 20):
            np.testing.assert_allclose(np.linalg.matrix_power(A, t), P @ np.diag(eigs ** t) @ P_inv, atol=1e-10)

    def test_trace_and_det_of_A_power_t(self):
        for t in (1, 4, 10, 20):
            At = np.linalg.matrix_power(self.A, t)
            self.assertAlmostEqual(float(np.trace(At)), float(np.sum(self.eigs ** t)), places=11)
            self.assertAlmostEqual(float(np.linalg.det(At)), float(np.prod(self.eigs)) ** t, places=11)


class TestTier1PowerIterationConvergence(unittest.TestCase):
    """Tier 1 Feature 2: Power Iteration Bound O(|lambda_2/lambda_1|^k)."""

    def setUp(self):
        self.A = np.array([[2.1, 0.8], [0.8, 1.2]], dtype=float)
        eigs, V = np.linalg.eigh(self.A)
        self.lam2, self.lam1 = float(eigs[0]), float(eigs[1])
        self.v2, self.v1 = V[:, 0], V[:, 1]

    def test_power_iteration_converges_to_dominant_eigenvector(self):
        b0 = np.array([0.2, 1.0])
        b = power_iteration(self.A, b0, 40)
        self.assertGreater(abs(float(np.dot(b, self.v1))), 1.0 - 1e-13)

    def test_rayleigh_quotient_of_power_iterate_approaches_lambda1(self):
        b = power_iteration(self.A, np.array([1.0, -0.5]), 35)
        rq = float(b @ self.A @ b)
        self.assertAlmostEqual(rq, self.lam1, places=12)

    def test_power_iteration_error_matches_ratio_bound(self):
        ratio = abs(self.lam2 / self.lam1)
        b0 = (self.v1 + self.v2) / math.sqrt(2.0)
        err0 = float(np.linalg.norm(b0 - self.v1))
        for k in (5, 10, 15, 20):
            bk = power_iteration(self.A, b0, k)
            if np.dot(bk, self.v1) < 0:
                bk = -bk
            err_k = float(np.linalg.norm(bk - self.v1))
            self.assertLessEqual(err_k, 2.5 * err0 * (ratio ** k) + 1e-14)

    def test_power_iteration_invariant_to_matrix_scaling(self):
        b0 = np.array([1.0, 2.0])
        b_a = power_iteration(self.A, b0, 20)
        b_s = power_iteration(100.0 * self.A, b0, 20)
        np.testing.assert_allclose(b_a, b_s, atol=1e-13)

    def test_power_iteration_3d_system(self):
        Q, _ = np.linalg.qr(np.random.default_rng(1202).normal(size=(3, 3)))
        A3 = Q @ np.diag([0.2, 0.9, 3.0]) @ Q.T
        b = power_iteration(A3, np.array([1.0, 1.0, 1.0]), 35)
        self.assertGreater(abs(float(np.dot(b, Q[:, 2]))), 1.0 - 1e-12)


class TestTier1HotellingDeflation(unittest.TestCase):
    """Tier 1 Feature 3: Hotelling Deflation A_2 = A - lambda_1 v_1 v_1^T & v_1^T v_2 = 0."""

    def setUp(self):
        self.A = np.array([[2.1, 0.8], [0.8, 1.2]], dtype=float)
        eigs, V = np.linalg.eigh(self.A)
        self.lam2, self.lam1 = float(eigs[0]), float(eigs[1])
        self.v2, self.v1 = V[:, 0], V[:, 1]
        self.A2 = self.A - self.lam1 * np.outer(self.v1, self.v1)

    def test_deflated_matrix_annihilates_v1(self):
        np.testing.assert_allclose(self.A2 @ self.v1, np.zeros(2), atol=1e-14)

    def test_deflated_matrix_preserves_v2_eigenpair(self):
        np.testing.assert_allclose(self.A2 @ self.v2, self.lam2 * self.v2, atol=1e-14)

    def test_power_iteration_on_deflated_recovers_orthogonal_v2(self):
        b0 = np.array([1.0, 0.5])
        b_v2 = power_iteration(self.A2, b0, 15)
        self.assertAlmostEqual(float(np.dot(b_v2, self.v1)), 0.0, places=13)
        self.assertGreater(abs(float(np.dot(b_v2, self.v2))), 1.0 - 1e-13)

    def test_sequential_deflation_4x4_symmetric(self):
        rng = np.random.default_rng(1203)
        Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        eigs = np.array([5.0, 3.0, 1.5, 0.4])
        A = Q @ np.diag(eigs) @ Q.T
        A_cur = A.copy()
        found_vecs = []
        for idx in range(4):
            v = power_iteration(A_cur, rng.normal(size=4), 60)
            lam = float(v @ A_cur @ v)
            self.assertAlmostEqual(lam, float(eigs[idx]), places=9)
            for prev in found_vecs:
                self.assertAlmostEqual(float(np.dot(v, prev)), 0.0, places=9)
            found_vecs.append(v)
            A_cur = A_cur - lam * np.outer(v, v)

    def test_deflation_trace_drops_by_lambda1(self):
        self.assertAlmostEqual(float(np.trace(self.A2)), float(np.trace(self.A)) - self.lam1, places=13)


class TestTier1CayleyHamilton2x2And3x3(unittest.TestCase):
    """Tier 1 Feature 4: Cayley-Hamilton p(A) = 0 on 2x2, 3x3 & A^-1."""

    def test_cayley_hamilton_2x2_exact_zero(self):
        A = np.array([[0.8, 0.3], [0.2, 0.7]])
        res = A @ A - np.trace(A) * A + np.linalg.det(A) * np.eye(2)
        np.testing.assert_allclose(res, np.zeros((2, 2)), atol=1e-14)

    def test_cayley_hamilton_2x2_power_100(self):
        A = np.array([[0.8, 0.3], [0.2, 0.7]])
        np.testing.assert_allclose(cayley_hamilton_2x2_power(A, 100), np.linalg.matrix_power(A, 100), atol=1e-13)

    def test_cayley_hamilton_2x2_inverse_formula(self):
        A = np.array([[4.0, 1.0], [2.0, 3.0]])
        A_inv_ch = (np.trace(A) * np.eye(2) - A) / np.linalg.det(A)
        np.testing.assert_allclose(A_inv_ch, np.linalg.inv(A), atol=1e-14)

    def test_cayley_hamilton_3x3_characteristic_polynomial(self):
        rng = np.random.default_rng(1204)
        A = rng.normal(size=(3, 3))
        coeffs = np.poly(A)  # [1, -c1, c2, -c3]
        pA = (
            coeffs[0] * np.linalg.matrix_power(A, 3)
            + coeffs[1] * (A @ A)
            + coeffs[2] * A
            + coeffs[3] * np.eye(3)
        )
        np.testing.assert_allclose(pA, np.zeros((3, 3)), atol=1e-12)

    def test_cayley_hamilton_4x4_characteristic_polynomial(self):
        rng = np.random.default_rng(1205)
        A = rng.normal(size=(4, 4))
        coeffs = np.poly(A)
        pA = sum(coeffs[k] * np.linalg.matrix_power(A, 4 - k) for k in range(5))
        np.testing.assert_allclose(pA, np.zeros((4, 4)), atol=1e-10)


class TestTier1MarkovAndPageRank(unittest.TestCase):
    """Tier 1 Feature 5: Markov / PageRank lambda_1 = 1 Stationary pi >= 0, sum pi = 1."""

    def test_column_stochastic_has_lambda1_equal_one(self):
        P = np.array([[0.8, 0.3], [0.2, 0.7]])
        eigs = np.linalg.eigvals(P)
        self.assertTrue(np.any(np.isclose(eigs, 1.0 + 0j, atol=1e-14)))

    def test_stationary_distribution_nonnegative_and_sums_to_one(self):
        P = np.array([[0.8, 0.3], [0.2, 0.7]])
        pi = power_iteration(P, np.array([0.5, 0.5]), 60)
        pi = np.abs(pi) / float(np.sum(np.abs(pi)))
        self.assertTrue(np.all(pi >= 0.0))
        self.assertAlmostEqual(float(np.sum(pi)), 1.0, places=14)
        np.testing.assert_allclose(P @ pi, pi, atol=1e-14)

    def test_google_pagerank_matrix_convergence(self):
        # 4-node directed web graph with dangling-free stochastic matrix
        H = np.array([
            [0.0, 0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0, 0.5],
            [0.0, 0.0, 0.5, 0.0],
        ])
        alpha = 0.85
        G = alpha * H + (1.0 - alpha) / 4.0 * np.ones((4, 4))
        pi = np.ones(4) / 4.0
        for _ in range(80):
            pi = G @ pi
        self.assertTrue(np.all(pi > 0.0))
        self.assertAlmostEqual(float(np.sum(pi)), 1.0, places=14)
        np.testing.assert_allclose(G @ pi, pi, atol=1e-12)

    def test_markov_second_eigenvalue_controls_total_variation_decay(self):
        P = np.array([[0.85, 0.25], [0.15, 0.75]])  # eigs 1.0, 0.60
        pi = np.array([0.25 / 0.40, 0.15 / 0.40])
        x = np.array([1.0, 0.0])
        for k in range(1, 15):
            x = P @ x
            self.assertLessEqual(float(np.linalg.norm(x - pi, 1)), 2.0 * (0.60 ** k) + 1e-13)

    def test_left_eigenvector_of_column_stochastic_is_all_ones(self):
        P = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.4], [0.1, 0.3, 0.5]])
        ones = np.ones(3)
        np.testing.assert_allclose(ones @ P, ones, atol=1e-14)


class TestTier1SpectralRadiusStability(unittest.TestCase):
    """Tier 1 Feature 6: Spectral Radius Dichotomy rho(A) < 1 vs rho(A) > 1."""

    def test_rho_less_than_one_vanishes(self):
        A = np.array([[0.7, 0.2], [-0.1, 0.6]])
        self.assertLess(float(np.max(np.abs(np.linalg.eigvals(A)))), 1.0)
        self.assertLess(float(np.linalg.norm(np.linalg.matrix_power(A, 60))), 1e-4)

    def test_rho_greater_than_one_explodes(self):
        A = np.array([[1.1, 0.2], [0.0, 0.9]])
        self.assertGreater(float(np.max(np.abs(np.linalg.eigvals(A)))), 1.0)
        self.assertGreater(float(np.linalg.norm(np.linalg.matrix_power(A, 80))), 1e3)

    def test_gelfand_spectral_radius_formula(self):
        A = np.array([[0.9, 10.0], [0.0, 0.85]])
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        approx = float(np.linalg.norm(np.linalg.matrix_power(A, 1000), 2)) ** (1.0 / 1000.0)
        self.assertAlmostEqual(approx, rho, places=2)

    def test_rotation_matrix_has_spectral_radius_one_neutral(self):
        th = 0.7
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        self.assertAlmostEqual(float(np.max(np.abs(np.linalg.eigvals(R)))), 1.0, places=14)
        np.testing.assert_allclose(np.linalg.norm(np.linalg.matrix_power(R, 200), 2), 1.0, atol=1e-11)

    def test_cayley_hamilton_4x4_inverse_via_adjugate_poly(self):
        A = np.array([[2.0, 1.0, 0.0, 0.0], [0.0, 3.0, 1.0, 0.0], [0.0, 0.0, 4.0, 1.0], [0.0, 0.0, 0.0, 5.0]])
        c = np.poly(A)  # [1, c1, c2, c3, c4], c4 = det(A) != 0
        # A^4 + c1 A^3 + c2 A^2 + c3 A + c4 I = 0 => A^-1 = -(A^3 + c1 A^2 + c2 A + c3 I)/c4
        A_inv_ch = -(np.linalg.matrix_power(A, 3) + c[1] * (A @ A) + c[2] * A + c[3] * np.eye(4)) / c[4]
        np.testing.assert_allclose(A_inv_ch, np.linalg.inv(A), atol=1e-11)


# =============================================================================
# TIER 2: BOUNDARY & CORNER CASES (25 TESTS)
# =============================================================================

class TestTier2AdversarialSpectralGap(unittest.TestCase):
    """Tier 2 Boundary 1: Adversarial Spectral Gap 0.98 vs 0.50 Slow/Fast Mixing."""

    def test_narrow_gap_098_retains_large_error_at_k40(self):
        A_slow = np.diag([1.0, 0.98])
        b0 = np.array([1.0, 1.0]) / math.sqrt(2.0)
        b40 = power_iteration(A_slow, b0, 40)
        err = float(np.linalg.norm(b40 - np.array([1.0, 0.0])))
        self.assertGreater(err, 0.35)

    def test_wide_gap_050_converges_below_1e_minus_12_at_k45(self):
        A_fast = np.diag([1.0, 0.50])
        b0 = np.array([1.0, 1.0]) / math.sqrt(2.0)
        b45 = power_iteration(A_fast, b0, 45)
        err = float(np.linalg.norm(b45 - np.array([1.0, 0.0])))
        self.assertLess(err, 1e-12)

    def test_equal_magnitude_eigenvalues_oscillates_without_converging(self):
        A_eq = np.diag([1.0, -1.0])
        b0 = np.array([1.0, 1.0]) / math.sqrt(2.0)
        b1 = power_iteration(A_eq, b0, 1)
        b2 = power_iteration(A_eq, b0, 2)
        np.testing.assert_allclose(b1, np.array([1.0, -1.0]) / math.sqrt(2.0), atol=1e-14)
        np.testing.assert_allclose(b2, b0, atol=1e-14)

    def test_complex_conjugate_eigenvalues_rotate_without_fixed_real_line(self):
        R = np.array([[0.0, -1.0], [1.0, 0.0]])  # eigs +-i
        b0 = np.array([1.0, 0.0])
        b1 = power_iteration(R, b0, 1)
        np.testing.assert_allclose(b1, np.array([0.0, 1.0]), atol=1e-15)

    def test_mixing_steps_ratio_formula(self):
        # Ratio of steps to hit error eps=1e-3: log(0.50)/log(0.98) > 30x
        steps_slow = math.log(1e-3) / math.log(0.98)
        steps_fast = math.log(1e-3) / math.log(0.50)
        self.assertGreater(steps_slow / steps_fast, 30.0)


class TestTier2DefectiveAndNilpotentMatrices(unittest.TestCase):
    """Tier 2 Boundary 2: Defective Jordan Blocks, Nilpotent & Zero-Eigenvalue Modes."""

    def test_jordan_block_power_grows_linearly_times_lambda_k(self):
        lam = 0.8
        J = np.array([[lam, 1.0], [0.0, lam]])
        for k in (1, 5, 10, 20):
            expected = np.array([[lam ** k, k * (lam ** (k - 1))], [0.0, lam ** k]])
            np.testing.assert_allclose(np.linalg.matrix_power(J, k), expected, atol=1e-13)

    def test_nilpotent_matrix_vanishes_at_index_n(self):
        N = np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
        self.assertFalse(np.allclose(N @ N, 0.0))
        np.testing.assert_allclose(N @ N @ N, np.zeros((3, 3)), atol=1e-15)

    def test_cayley_hamilton_still_holds_for_defective_matrix(self):
        J = np.array([[3.0, 1.0], [0.0, 3.0]])
        res = J @ J - np.trace(J) * J + np.linalg.det(J) * np.eye(2)
        np.testing.assert_allclose(res, np.zeros((2, 2)), atol=1e-14)

    def test_transient_growth_before_decay_when_rho_less_than_one(self):
        # Norm of A^k can initially spike when non-normal even if rho(A) < 1
        J = np.array([[0.8, 4.0], [0.0, 0.8]])
        self.assertGreater(float(np.linalg.norm(J @ J, 2)), float(np.linalg.norm(J, 2)))
        self.assertLess(float(np.linalg.norm(np.linalg.matrix_power(J, 120), 2)), 1e-8)

    def test_orthogonal_start_vector_stays_in_subdominant_eigenspace(self):
        A = np.diag([5.0, 2.0])
        b = power_iteration(A, np.array([0.0, 1.0]), 20)
        np.testing.assert_allclose(b, np.array([0.0, 1.0]), atol=1e-15)


class TestTier2NegativeAndSignFlippingEigenvalues(unittest.TestCase):
    """Tier 2 Boundary 3: Dominant Negative Eigenvalue & Sign Alternation."""

    def test_dominant_negative_eigenvalue_wins_power_iteration(self):
        A = np.diag([2.0, -4.0])
        b = power_iteration(A, np.array([1.0, 1.0]), 25)
        self.assertGreater(abs(float(b[1])), 1.0 - 1e-7)

    def test_negative_eigenvalue_alternates_sign_each_step(self):
        A = np.diag([-3.0, 1.0])
        b0 = np.array([1.0, 0.0])
        b1 = power_iteration(A, b0, 1)
        b2 = power_iteration(A, b0, 2)
        self.assertLess(float(b1[0]), 0.0)
        self.assertGreater(float(b2[0]), 0.0)

    def test_zero_eigenvalue_collapses_in_one_step(self):
        A = np.array([[2.0, 0.0], [0.0, 0.0]])
        x = np.array([0.0, 5.0])
        np.testing.assert_allclose(A @ x, np.zeros(2), atol=1e-15)

    def test_idempotent_projector_A_power_100_equals_A(self):
        v = np.array([0.6, 0.8])
        P_proj = np.outer(v, v)
        np.testing.assert_allclose(np.linalg.matrix_power(P_proj, 100), P_proj, atol=1e-13)
        np.testing.assert_allclose(cayley_hamilton_2x2_power(P_proj, 100), P_proj, atol=1e-13)

    def test_involution_matrix_alternates_I_and_A(self):
        H = np.array([[0.6, 0.8], [0.8, -0.6]])
        np.testing.assert_allclose(cayley_hamilton_2x2_power(H, 99), H, atol=1e-13)
        np.testing.assert_allclose(cayley_hamilton_2x2_power(H, 100), np.eye(2), atol=1e-13)


class TestTier2BoundaryDimensionsAndNormalization(unittest.TestCase):
    """Tier 2 Boundary 4: 1x1, Identity, Singular & Extreme Scale Guards."""

    def test_1x1_dynamical_system(self):
        A = np.array([[0.5]])
        self.assertAlmostEqual(float(np.linalg.matrix_power(A, 10)[0, 0]), 2.0 ** -10, places=14)

    def test_identity_matrix_all_vectors_fixed(self):
        I3 = np.eye(3)
        x = np.array([1.5, -2.0, 0.7])
        np.testing.assert_allclose(np.linalg.matrix_power(I3, 50) @ x, x, atol=1e-15)

    def test_power_iteration_handles_large_eigenvalue_without_overflow(self):
        A = np.diag([1e6, 1e2])
        b = power_iteration(A, np.array([1.0, 1.0]), 50)
        np.testing.assert_allclose(b, np.array([1.0, 0.0]), atol=1e-15)

    def test_power_iteration_handles_tiny_eigenvalue_without_underflow(self):
        A = np.diag([1e-6, 1e-10])
        b = power_iteration(A, np.array([1.0, 1.0]), 50)
        np.testing.assert_allclose(b, np.array([1.0, 0.0]), atol=1e-15)

    def test_singular_matrix_fails_cayley_hamilton_inverse(self):
        A_sing = np.array([[1.0, 2.0], [2.0, 4.0]])
        self.assertAlmostEqual(float(np.linalg.det(A_sing)), 0.0, places=15)
        with self.assertRaises(np.linalg.LinAlgError):
            np.linalg.inv(A_sing)


class TestTier2MarkovBoundaryCases(unittest.TestCase):
    """Tier 2 Boundary 5: Periodic, Reducible & Absorbing Markov Chains."""

    def test_periodic_two_state_chain_does_not_mix(self):
        P_per = np.array([[0.0, 1.0], [1.0, 0.0]])
        eigs = np.sort(np.linalg.eigvals(P_per).real)
        np.testing.assert_allclose(eigs, [-1.0, 1.0], atol=1e-14)
        x = np.array([1.0, 0.0])
        np.testing.assert_allclose(np.linalg.matrix_power(P_per, 101) @ x, np.array([0.0, 1.0]))

    def test_absorbing_state_chain_converges_to_corner(self):
        P_abs = np.array([[1.0, 0.3], [0.0, 0.7]])
        x = np.linalg.matrix_power(P_abs, 50) @ np.array([0.0, 1.0])
        np.testing.assert_allclose(x, np.array([1.0, 0.0]), atol=1e-7)

    def test_doubly_stochastic_chain_has_uniform_stationary(self):
        P_ds = np.array([[0.5, 0.3, 0.2], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]])
        pi = np.ones(3) / 3.0
        np.testing.assert_allclose(P_ds @ pi, pi, atol=1e-14)

    def test_power_iteration_zero_output_guard(self):
        Z = np.zeros((2, 2))
        b = power_iteration(Z, np.array([1.0, 0.0]), 3)
        np.testing.assert_allclose(b, np.array([1.0, 0.0]))

    def test_jury_schur_stability_boundary_2x2(self):
        # Strictly inside unit disk iff |Tr| < 1 + det < 2
        A_stable = np.array([[0.5, 0.2], [-0.3, 0.4]])
        tr, det = float(np.trace(A_stable)), float(np.linalg.det(A_stable))
        self.assertLess(abs(tr), 1.0 + det)
        self.assertLess(1.0 + det, 2.0)
        self.assertLess(float(np.max(np.abs(np.linalg.eigvals(A_stable)))), 1.0)


# =============================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS (10 TESTS)
# =============================================================================

class TestTier3CrossFeatureCombinations(unittest.TestCase):
    """Tier 3: Inverse Iteration, Matrix Exponential, Krylov Span & Deflation."""

    def test_inverse_iteration_finds_smallest_magnitude_eigenvector(self):
        A = np.array([[4.0, 1.0], [1.0, 2.0]])
        eigs, V = np.linalg.eigh(A)
        b = power_iteration(np.linalg.inv(A), np.array([1.0, 0.5]), 25)
        self.assertGreater(abs(float(np.dot(b, V[:, 0]))), 1.0 - 1e-12)

    def test_shifted_inverse_iteration_targets_interior_eigenvalue(self):
        Q, _ = np.linalg.qr(np.random.default_rng(1230).normal(size=(3, 3)))
        A = Q @ np.diag([1.0, 4.2, 10.0]) @ Q.T
        sigma = 4.0
        b = power_iteration(np.linalg.inv(A - sigma * np.eye(3)), np.ones(3), 25)
        self.assertGreater(abs(float(np.dot(b, Q[:, 1]))), 1.0 - 1e-12)

    def test_cayley_hamilton_agrees_with_spectral_power_decomposition(self):
        A = np.array([[0.8, 0.3], [0.2, 0.7]])
        lam, P = np.linalg.eig(A)
        A50_spec = P @ np.diag(lam ** 50) @ np.linalg.inv(P)
        A50_ch = cayley_hamilton_2x2_power(A, 50)
        np.testing.assert_allclose(A50_ch, A50_spec.real, atol=1e-13)

    def test_krylov_subspace_dimension_capped_by_minimal_polynomial(self):
        A = np.array([[2.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 5.0]])
        v = np.array([1.0, 0.5, 1.0])
        K = np.column_stack([v, A @ v, (A @ A) @ v, np.linalg.matrix_power(A, 3) @ v])
        self.assertLessEqual(int(np.linalg.matrix_rank(K)), 3)

    def test_symmetric_deflation_reconstructs_full_matrix(self):
        A = np.array([[2.1, 0.8], [0.8, 1.2]])
        v1 = power_iteration(A, np.array([1.0, 0.0]), 40)
        l1 = float(v1 @ A @ v1)
        A2 = A - l1 * np.outer(v1, v1)
        v2 = power_iteration(A2, np.array([0.0, 1.0]), 10)
        l2 = float(v2 @ A2 @ v2)
        np.testing.assert_allclose(l1 * np.outer(v1, v1) + l2 * np.outer(v2, v2), A, atol=1e-12)


class TestTier3DynamicalSystemsAndPolynomials(unittest.TestCase):
    """Tier 3: Continuous-Time Matrix Exponential Discretization & Companion Matrix."""

    def test_euler_discretization_stability_matches_spectral_radius(self):
        A_cont = np.array([[-2.0, 1.0], [0.0, -3.0]])
        dt = 0.2
        M = np.eye(2) + dt * A_cont
        self.assertLess(float(np.max(np.abs(np.linalg.eigvals(M)))), 1.0)
        np.testing.assert_allclose(np.linalg.matrix_power(M, 80), np.zeros((2, 2)), atol=1e-8)

    def test_companion_matrix_characteristic_poly_matches_monic_coefficients(self):
        # p(lam) = lam^3 - 6 lam^2 + 11 lam - 6 = (lam-1)(lam-2)(lam-3)
        C = np.array([[0.0, 0.0, 6.0], [1.0, 0.0, -11.0], [0.0, 1.0, 6.0]])
        eigs = np.sort(np.linalg.eigvals(C).real)
        np.testing.assert_allclose(eigs, [1.0, 2.0, 3.0], atol=1e-12)

    def test_fibonacci_matrix_power_via_diagonalization(self):
        F = np.array([[1.0, 1.0], [1.0, 0.0]])
        F10 = np.linalg.matrix_power(F, 10)
        self.assertAlmostEqual(float(F10[0, 1]), 55.0, places=10)
        self.assertAlmostEqual(float(F10[0, 0]), 89.0, places=10)

    def test_similar_matrices_share_cayley_hamilton_coefficients(self):
        A = np.array([[1.5, 0.4], [0.2, 0.9]])
        P = np.array([[2.0, 1.0], [1.0, 1.0]])
        B = P @ A @ np.linalg.inv(P)
        np.testing.assert_allclose(np.poly(A), np.poly(B), atol=1e-13)

    def test_power_iteration_invariant_under_orthogonal_similarity(self):
        A = np.array([[2.1, 0.8], [0.8, 1.2]])
        Q = np.array([[0.6, -0.8], [0.8, 0.6]])
        B = Q @ A @ Q.T
        b0 = np.array([1.0, -0.3])
        np.testing.assert_allclose(
            Q @ power_iteration(A, b0, 25),
            power_iteration(B, Q @ b0, 25),
            atol=1e-12,
        )


# =============================================================================
# TIER 4: REAL-WORLD ML & GATE CS/DA SCENARIOS (10 TESTS)
# =============================================================================

class TestTier4MLApplications(unittest.TestCase):
    """Tier 4 ML: RNN Gradient Vanishing/Explosion, PageRank & Top-k PCA Deflation."""

    def test_ml_rnn_vanishing_vs_exploding_gradients(self):
        rng = np.random.default_rng(1240)
        Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        W_vanish = Q @ np.diag(np.full(8, 0.85)) @ Q.T
        W_explode = Q @ np.diag(np.full(8, 1.15)) @ Q.T
        g0 = rng.normal(size=8)
        g_van = np.linalg.matrix_power(W_vanish, 50) @ g0
        g_exp = np.linalg.matrix_power(W_explode, 50) @ g0
        self.assertLess(float(np.linalg.norm(g_van)), 1e-3 * float(np.linalg.norm(g0)))
        self.assertGreater(float(np.linalg.norm(g_exp)), 1e2 * float(np.linalg.norm(g0)))

    def test_ml_orthogonal_rnn_preserves_gradient_norm(self):
        rng = np.random.default_rng(1241)
        Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        g0 = rng.normal(size=16)
        g50 = np.linalg.matrix_power(Q, 50) @ g0
        self.assertAlmostEqual(float(np.linalg.norm(g50)), float(np.linalg.norm(g0)), places=11)

    def test_ml_spectral_normalization_caps_lipschitz_constant(self):
        rng = np.random.default_rng(1242)
        W = rng.normal(size=(6, 4))
        u = power_iteration(W @ W.T, rng.normal(size=6), 60)
        sigma1_est = math.sqrt(float(u @ (W @ W.T) @ u))
        W_sn = W / sigma1_est
        self.assertAlmostEqual(float(np.linalg.norm(W_sn, 2)), 1.0, places=10)

    def test_ml_top2_pca_components_via_power_and_deflation(self):
        rng = np.random.default_rng(1243)
        X = rng.normal(size=(200, 4)) @ np.diag([5.0, 2.5, 0.8, 0.2])
        X -= X.mean(axis=0)
        S = (X.T @ X) / (len(X) - 1)
        v1 = power_iteration(S, np.ones(4), 40)
        l1 = float(v1 @ S @ v1)
        v2 = power_iteration(S - l1 * np.outer(v1, v1), np.array([1.0, -1.0, 0.5, -0.5]), 40)
        _, Q_ref = np.linalg.eigh(S)
        self.assertGreater(abs(float(np.dot(v1, Q_ref[:, -1]))), 1.0 - 1e-10)
        self.assertGreater(abs(float(np.dot(v2, Q_ref[:, -2]))), 1.0 - 1e-10)

    def test_ml_pagerank_teleportation_accelerates_mixing(self):
        # Two weakly coupled components: 0<->1 and 2<->3 with 0.01 bridge -> slow mixing without teleport
        H = np.array([
            [0.0, 0.99, 0.01, 0.0],
            [0.99, 0.0, 0.0, 0.01],
            [0.01, 0.0, 0.0, 0.99],
            [0.0, 0.01, 0.99, 0.0],
        ])
        G = 0.85 * H + 0.15 / 4.0 * np.ones((4, 4))
        eigs_H = np.sort(np.abs(np.linalg.eigvals(H)))
        eigs_G = np.sort(np.abs(np.linalg.eigvals(G)))
        self.assertGreater(float(eigs_H[-2]), 0.97)
        self.assertLessEqual(float(eigs_G[-2]), 0.85 + 1e-12)


class TestTier4GATECSDA(unittest.TestCase):
    """Tier 4 GATE CS/DA: Cayley-Hamilton & Markov 10-Second Shortcuts."""

    def test_gate_2x2_markov_stationary_shortcut(self):
        a, b = 0.2, 0.3
        P = np.array([[1.0 - a, b], [a, 1.0 - b]])
        pi_shortcut = np.array([b, a]) / (a + b)
        np.testing.assert_allclose(P @ pi_shortcut, pi_shortcut, atol=1e-15)
        eigs = np.sort(np.linalg.eigvals(P).real)
        np.testing.assert_allclose(eigs, [1.0 - a - b, 1.0], atol=1e-14)

    def test_gate_cayley_hamilton_high_polynomial_via_remainder(self):
        # A has eigs 2 and 1 => Tr(A)=3, det(A)=2 => p(lam) = lam^2 - 3*lam + 2
        A = np.array([[3.0, -2.0], [1.0, 0.0]])
        # Evaluate A^6 - 3 A^5 + 2 A^4 + 5 A - 3 I = A^4(A^2 - 3A + 2I) + 5A - 3I = 5A - 3I
        expr = (
            np.linalg.matrix_power(A, 6)
            - 3.0 * np.linalg.matrix_power(A, 5)
            + 2.0 * np.linalg.matrix_power(A, 4)
            + 5.0 * A
            - 3.0 * np.eye(2)
        )
        np.testing.assert_allclose(expr, 5.0 * A - 3.0 * np.eye(2), atol=1e-11)

    def test_gate_cayley_hamilton_inverse_3x3_shortcut(self):
        # A^3 - 6A^2 + 11A - 6I = 0 => A^-1 = (A^2 - 6A + 11I)/6
        A = np.diag([1.0, 2.0, 3.0])
        A_inv_ch = (A @ A - 6.0 * A + 11.0 * np.eye(3)) / 6.0
        np.testing.assert_allclose(A_inv_ch, np.linalg.inv(A), atol=1e-14)

    def test_gate_trace_of_A_cube_shortcut(self):
        A = np.array([[2.0, 1.0], [1.0, 2.0]])  # eigs 3, 1
        self.assertAlmostEqual(float(np.trace(np.linalg.matrix_power(A, 3))), 3.0 ** 3 + 1.0 ** 3, places=13)

    def test_gate_power_iteration_ignores_sign_when_picking_dominant(self):
        A = np.array([[-5.0, 0.0], [0.0, 4.0]])
        b = power_iteration(A, np.array([1.0, 1.0]), 30)
        self.assertGreater(abs(float(b[0])), 1.0 - 1e-3)


# =============================================================================
# TIER 5: STATIC AST & SYNTAX INTEGRITY (5 TESTS)
# =============================================================================

class TestSprint12ASTAndSyntax(unittest.TestCase):
    """Tier 5: Static AST verification resolving repo root via Path(__file__).resolve().parents[1]."""

    REPO_ROOT = Path(__file__).resolve().parents[1]
    SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_12_dynamical_systems_power" / "scene_dynamical_systems_power.py"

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

    def test_scene_classes_defined(self):
        tree = self._get_ast()
        classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        expected = {
            "BaseDynamicalSystemsPowerScene",
            "Act1PhasePortraitSwarm",
            "Act2PowerIterationDeflation",
            "Act3CayleyHamiltonPowers",
            "Act4SpectralRadiusMixing",
            "DynamicalSystemsPowerScene",
        }
        self.assertTrue(expected.issubset(classes), f"Missing classes: {expected - classes}")

    def test_hud_panel_right_angle_and_set_color_by_tex_present(self):
        tree = self._get_ast()
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertIn("make_hud_panel", {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)})
        self.assertIn("RightAngle", names)
        self.assertIn("set_color_by_tex", attrs)
        self.assertIn("ValueTracker", names)

    def test_no_forbidden_execution_calls(self):
        tree = self._get_ast()
        forbidden = {"eval", "exec"}
        found = [
            (node.func.id, getattr(node, "lineno", "?"))
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden
        ]
        self.assertEqual(found, [], f"Forbidden calls: {found}")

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
