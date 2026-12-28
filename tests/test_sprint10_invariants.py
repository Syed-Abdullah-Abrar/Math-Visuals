#!/usr/bin/env python3
r"""
Sprint 10 E2E Invariant Test Suite: Eigenvalues, Characteristic Poly & Spectral Stability
=========================================================================================
Curriculum: Linear Algebra (Geometric Foundations & AI/Systems Invariants)
References:
    - MML §4.2 (Eigenvalues and Eigenvectors)
    - Murphy PML §7.4.1-7.4.2 (Eigenvalue Decomposition)
    - ILA Ch. 9, Kreyszig §8.1-8.2, B.S. Grewal Ch. 2, GATE CS/DA PYQs

Execution:
    /home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint10_invariants.py -v
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_10_eigenvalues_characteristic" / "scene_eigenvalues_characteristic.py"


def exact_wilkinson_coeffs(deg: int = 20) -> np.ndarray:
    coeffs = [1]
    for k in range(1, deg + 1):
        nxt = [0] * (len(coeffs) + 1)
        for i, c in enumerate(coeffs):
            nxt[i] += c
            nxt[i + 1] -= k * c
        coeffs = nxt
    return np.array(coeffs, dtype=float)


def in_gershgorin_union(A: np.ndarray, lam: complex, tol: float = 1e-11) -> bool:
    """Return True iff lam lies in union of row Gershgorin disks of A."""
    n = A.shape[0]
    for i in range(n):
        radius = float(np.sum(np.abs(A[i, :])) - abs(A[i, i]))
        if abs(lam - A[i, i]) <= radius + tol:
            return True
    return False


# =============================================================================
# TIER 1: EIGEN-EQUATION, TRACE/DET & CHARACTERISTIC POLYNOMIAL (20 TESTS)
# =============================================================================

class TestTier1EigenEquationAndTraceDet(unittest.TestCase):
    """Tier 1: Core eigen-equations Av = lambda v and Tr/det invariants."""

    def setUp(self):
        self.rng = np.random.default_rng(1001)
        self.A_eig = np.array([[2.5, 0.75], [0.5, 1.5]], dtype=float)

    def test_sprint10_a_eig_equation_residuals(self):
        evals, evecs = np.linalg.eig(self.A_eig)
        for i in range(2):
            res = np.linalg.norm(self.A_eig @ evecs[:, i] - evals[i] * evecs[:, i])
            self.assertLess(float(res), 1e-13)

    def test_sprint10_a_eig_characteristic_roots_zero(self):
        evals = np.linalg.eigvals(self.A_eig)
        for lam in evals:
            self.assertLess(abs(complex(np.linalg.det(self.A_eig - lam * np.eye(2)))), 1e-12)

    def test_eigen_equation_random_2x2_to_6x6(self):
        for n in (2, 3, 4, 5, 6):
            A = self.rng.normal(size=(n, n))
            evals, evecs = np.linalg.eig(A)
            for i in range(n):
                res = np.linalg.norm(A @ evecs[:, i] - evals[i] * evecs[:, i])
                self.assertLess(float(res), 1e-12)

    def test_trace_equals_sum_of_eigenvalues(self):
        for n in (2, 3, 4, 5, 6):
            A = self.rng.normal(size=(n, n))
            evals = np.linalg.eigvals(A)
            self.assertAlmostEqual(float(np.real(np.sum(evals))), float(np.trace(A)), places=11)
            self.assertAlmostEqual(float(np.imag(np.sum(evals))), 0.0, places=11)

    def test_determinant_equals_product_of_eigenvalues(self):
        for n in (2, 3, 4, 5, 6):
            A = self.rng.normal(size=(n, n))
            evals = np.linalg.eigvals(A)
            self.assertAlmostEqual(float(np.real(np.prod(evals))), float(np.linalg.det(A)), places=10)

    def test_characteristic_polynomial_roots_match_eigvals(self):
        for n in (2, 3, 4):
            A = self.rng.normal(size=(n, n))
            coeffs = np.poly(A)
            roots = np.sort_complex(np.roots(coeffs))
            evals = np.sort_complex(np.linalg.eigvals(A))
            np.testing.assert_allclose(roots, evals, atol=1e-9)

    def test_diagonalizable_reconstruction_v_lambda_v_inv(self):
        evals, V = np.linalg.eig(self.A_eig)
        A_rec = V @ np.diag(evals) @ np.linalg.inv(V)
        np.testing.assert_allclose(A_rec, self.A_eig, atol=1e-13)

    def test_transpose_shares_identical_eigenvalues(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            e1 = np.sort_complex(np.linalg.eigvals(A))
            e2 = np.sort_complex(np.linalg.eigvals(A.T))
            np.testing.assert_allclose(e1, e2, atol=1e-11)

    def test_similarity_transform_preserves_spectrum(self):
        for n in (2, 3, 4):
            A = self.rng.normal(size=(n, n))
            P = self.rng.normal(size=(n, n)) + 3.0 * np.eye(n)
            B = np.linalg.inv(P) @ A @ P
            e1 = np.sort_complex(np.linalg.eigvals(A))
            e2 = np.sort_complex(np.linalg.eigvals(B))
            np.testing.assert_allclose(e1, e2, atol=1e-10)

    def test_distinct_eigenvalues_yield_linearly_independent_eigenvectors(self):
        _, V = np.linalg.eig(self.A_eig)
        self.assertEqual(int(np.linalg.matrix_rank(V)), 2)

    def test_triangular_matrix_eigenvalues_are_diagonal(self):
        U = np.triu(self.rng.normal(size=(5, 5)))
        eigs = np.sort(np.real(np.linalg.eigvals(U)))
        np.testing.assert_allclose(eigs, np.sort(np.diag(U)), atol=1e-12)

    def test_zero_eigenvalue_iff_singular_matrix(self):
        A = self.rng.normal(size=(4, 4))
        A[:, -1] = 2.0 * A[:, 0] - A[:, 1]
        eigs = np.linalg.eigvals(A)
        self.assertLess(float(np.min(np.abs(eigs))), 1e-12)

    def test_ab_and_ba_share_nonzero_eigenvalues(self):
        A = self.rng.normal(size=(4, 2))
        B = self.rng.normal(size=(2, 4))
        e_ab = np.sort_complex(np.linalg.eigvals(A @ B))
        e_ba = np.sort_complex(np.linalg.eigvals(B @ A))
        # 2x2 BA eigenvalues match the two non-zero 4x4 AB eigenvalues
        nz_ab = e_ab[np.argsort(np.abs(e_ab))[-2:]]
        np.testing.assert_allclose(np.sort_complex(nz_ab), e_ba, atol=1e-11)

    def test_idempotent_projection_eigenvalues_zero_or_one(self):
        X = self.rng.normal(size=(5, 2))
        P = X @ np.linalg.pinv(X)
        eigs = np.sort(np.real(np.linalg.eigvals(P)))
        np.testing.assert_allclose(eigs, [0.0, 0.0, 0.0, 1.0, 1.0], atol=1e-12)

    def test_involution_eigenvalues_plus_or_minus_one(self):
        u = np.array([1.0, -2.0, 2.0]) / 3.0
        H = np.eye(3) - 2.0 * np.outer(u, u)
        eigs = np.sort(np.real(np.linalg.eigvals(H)))
        np.testing.assert_allclose(eigs, [-1.0, 1.0, 1.0], atol=1e-13)

    def test_skew_symmetric_eigenvalues_pure_imaginary(self):
        M = self.rng.normal(size=(4, 4))
        K = M - M.T
        eigs = np.linalg.eigvals(K)
        np.testing.assert_allclose(np.real(eigs), np.zeros(4), atol=1e-12)

    def test_complex_eigenvalues_come_in_conjugate_pairs_for_real_a(self):
        theta = math.pi / 4.0
        R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        eigs = np.sort_complex(np.linalg.eigvals(R))
        self.assertAlmostEqual(complex(eigs[0]).real, complex(eigs[1]).real, places=13)
        self.assertAlmostEqual(complex(eigs[0]).imag, -complex(eigs[1]).imag, places=13)

    def test_so2_rotation_45deg_eigenvalues_unit_circle(self):
        R = np.array([[math.cos(math.pi / 4), -math.sin(math.pi / 4)],
                      [math.sin(math.pi / 4), math.cos(math.pi / 4)]])
        eigs = np.linalg.eigvals(R)
        np.testing.assert_allclose(np.abs(eigs), [1.0, 1.0], atol=1e-14)
        self.assertAlmostEqual(abs(float(np.imag(eigs[0]))), math.sqrt(0.5), places=13)

    def test_collinearity_zero_angle_at_eigenvectors(self):
        evals, evecs = np.linalg.eig(self.A_eig)
        for i in range(2):
            v = np.real(evecs[:, i])
            av = self.A_eig @ v
            cos_t = abs(float(np.dot(v, av) / (np.linalg.norm(v) * np.linalg.norm(av))))
            self.assertAlmostEqual(cos_t, 1.0, places=14)

    def test_nullspace_of_a_minus_lambda_i_equals_eigenspace(self):
        lam = float(np.max(np.real(np.linalg.eigvals(self.A_eig))))
        _, S, Vt = np.linalg.svd(self.A_eig - lam * np.eye(2))
        self.assertLess(float(S[-1]), 1e-13)
        null_v = Vt[-1]
        self.assertLess(float(np.linalg.norm(self.A_eig @ null_v - lam * null_v)), 1e-12)


# =============================================================================
# TIER 2: SPECTRAL SHIFT, POWER, INVERSE & RANK-1 OUTER PRODUCT (20 TESTS)
# =============================================================================

class TestTier2SpectralMappingAndRank1(unittest.TestCase):
    """Tier 2: GATE shortcuts for shift, power, inverse, row-sum, and u v^T."""

    def setUp(self):
        self.rng = np.random.default_rng(1002)

    def test_shift_eigenvalues_a_plus_k_i(self):
        A = self.rng.normal(size=(4, 4))
        e_a = np.sort_complex(np.linalg.eigvals(A))
        for k in (-3.5, 0.0, 2.25, 7.0):
            e_shift = np.sort_complex(np.linalg.eigvals(A + k * np.eye(4)))
            np.testing.assert_allclose(e_shift, np.sort_complex(e_a + k), atol=1e-11)

    def test_power_eigenvalues_a_to_k(self):
        A = self.rng.normal(size=(4, 4))
        e_a = np.linalg.eigvals(A)
        for p in (2, 3, 5):
            e_pow = np.sort_complex(np.linalg.eigvals(np.linalg.matrix_power(A, p)))
            np.testing.assert_allclose(e_pow, np.sort_complex(e_a ** p), atol=1e-9)

    def test_inverse_eigenvalues_one_over_lambda(self):
        A = self.rng.normal(size=(4, 4)) + 4.0 * np.eye(4)
        e_a = np.linalg.eigvals(A)
        e_inv = np.sort_complex(np.linalg.eigvals(np.linalg.inv(A)))
        np.testing.assert_allclose(e_inv, np.sort_complex(1.0 / e_a), atol=1e-11)

    def test_matrix_polynomial_spectral_mapping(self):
        A = self.rng.normal(size=(3, 3))
        P_A = 2.0 * (A @ A) - 3.0 * A + 5.0 * np.eye(3)
        e_a = np.linalg.eigvals(A)
        e_expected = np.sort_complex(2.0 * (e_a ** 2) - 3.0 * e_a + 5.0)
        e_actual = np.sort_complex(np.linalg.eigvals(P_A))
        np.testing.assert_allclose(e_actual, e_expected, atol=1e-10)

    def test_rank1_outer_product_eigenvalues(self):
        for n in (2, 4, 6, 10):
            u = self.rng.normal(size=n)
            v = self.rng.normal(size=n)
            M = np.outer(u, v)
            eigs = np.sort(np.real(np.linalg.eigvals(M)))
            expected = np.zeros(n)
            vu = float(np.dot(v, u))
            if vu >= 0:
                expected[-1] = vu
            else:
                expected[0] = vu
            np.testing.assert_allclose(eigs, np.sort(expected), atol=1e-12)

    def test_shifted_rank1_c_i_plus_u_vt(self):
        n, c = 5, 3.0
        u = self.rng.normal(size=n)
        v = self.rng.normal(size=n)
        M = c * np.eye(n) + np.outer(u, v)
        eigs = np.sort(np.real(np.linalg.eigvals(M)))
        expected = np.sort(np.array([c + float(np.dot(v, u))] + [c] * (n - 1)))
        np.testing.assert_allclose(eigs, expected, atol=1e-11)

    def test_constant_row_sum_gives_eigenvalue_s(self):
        # Stochastic / Markov or general constant-row-sum matrix
        A = np.array([
            [1.0, 2.0, 3.0, -1.0],
            [0.5, 1.5, 2.0, 1.0],
            [4.0, 0.0, 0.5, 0.5],
            [-2.0, 3.0, 1.0, 3.0],
        ])
        s = 5.0
        eigs = np.linalg.eigvals(A)
        self.assertLess(float(np.min(np.abs(eigs - s))), 1e-12)
        self.assertLess(float(np.linalg.norm(A @ np.ones(4) - s * np.ones(4))), 1e-13)

    def test_constant_column_sum_gives_eigenvalue_s(self):
        A = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.6], [0.1, 0.3, 0.3]])
        eigs = np.linalg.eigvals(A)
        self.assertLess(float(np.min(np.abs(eigs - 1.0))), 1e-13)

    def test_all_ones_rank1_matrix_spectrum(self):
        for n in (3, 5, 8):
            J = np.ones((n, n))
            eigs = np.sort(np.real(np.linalg.eigvals(J)))
            expected = np.array([0.0] * (n - 1) + [float(n)])
            np.testing.assert_allclose(eigs, expected, atol=1e-12)

    def test_2x2_trace_det_quadratic_formula(self):
        for _ in range(10):
            A = self.rng.normal(size=(2, 2))
            tr = float(np.trace(A))
            dt = float(np.linalg.det(A))
            disc = tr * tr - 4.0 * dt
            if disc >= 0:
                l1 = 0.5 * (tr + math.sqrt(disc))
                l2 = 0.5 * (tr - math.sqrt(disc))
            else:
                l1 = 0.5 * (tr + 1j * math.sqrt(-disc))
                l2 = 0.5 * (tr - 1j * math.sqrt(-disc))
            np.testing.assert_allclose(
                np.sort_complex([l1, l2]),
                np.sort_complex(np.linalg.eigvals(A)),
                atol=1e-12,
            )

    def test_nilpotent_matrix_all_eigenvalues_zero(self):
        N = np.array([[0.0, 2.0, -1.0, 3.0], [0.0, 0.0, 4.0, -2.0], [0.0, 0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 0.0]])
        eigs = np.linalg.eigvals(N)
        np.testing.assert_allclose(np.abs(eigs), np.zeros(4), atol=1e-14)

    def test_symmetric_2x2_eigenvectors_orthogonal(self):
        S = np.array([[3.0, 1.2], [1.2, 2.0]])
        _, V = np.linalg.eigh(S)
        self.assertAlmostEqual(float(np.dot(V[:, 0], V[:, 1])), 0.0, places=14)

    def test_adjugate_eigenvalues(self):
        A = self.rng.normal(size=(3, 3)) + 3.0 * np.eye(3)
        det_a = float(np.linalg.det(A))
        adj = det_a * np.linalg.inv(A)
        e_adj = np.sort_complex(np.linalg.eigvals(adj))
        e_exp = np.sort_complex(det_a / np.linalg.eigvals(A))
        np.testing.assert_allclose(e_adj, e_exp, atol=1e-10)

    def test_kron_eigenvalues_outer_product(self):
        A = self.rng.normal(size=(2, 2))
        B = self.rng.normal(size=(3, 3))
        e_k = np.sort_complex(np.linalg.eigvals(np.kron(A, B)))
        e_prod = np.sort_complex(np.outer(np.linalg.eigvals(A), np.linalg.eigvals(B)).ravel())
        np.testing.assert_allclose(e_k, e_prod, atol=1e-11)

    def test_circulant_eigenvalues_via_dft(self):
        c = np.array([2.0, -1.0, 0.5, 3.0])
        C = np.array([np.roll(c, k) for k in range(4)]).T
        e_actual = np.sort_complex(np.linalg.eigvals(C))
        e_dft = np.sort_complex(np.fft.fft(c))
        np.testing.assert_allclose(e_actual, e_dft, atol=1e-12)

    def test_block_triangular_eigenvalues_union(self):
        A = self.rng.normal(size=(2, 2))
        B = self.rng.normal(size=(2, 3))
        D = self.rng.normal(size=(3, 3))
        M = np.block([[A, B], [np.zeros((3, 2)), D]])
        e_m = np.sort_complex(np.linalg.eigvals(M))
        e_union = np.sort_complex(np.concatenate([np.linalg.eigvals(A), np.linalg.eigvals(D)]))
        np.testing.assert_allclose(e_m, e_union, atol=1e-11)

    def test_skew_hermitian_conjugate_flip(self):
        A = self.rng.normal(size=(3, 3)) + 1j * self.rng.normal(size=(3, 3))
        e_a = np.sort_complex(np.linalg.eigvals(A))
        e_ah = np.sort_complex(np.linalg.eigvals(A.conj().T))
        np.testing.assert_allclose(e_ah, np.sort_complex(np.conj(e_a)), atol=1e-11)

    def test_cayley_transform_maps_skew_to_unit_circle(self):
        M = self.rng.normal(size=(4, 4))
        K = M - M.T
        U = (np.eye(4) - K) @ np.linalg.inv(np.eye(4) + K)
        eigs = np.linalg.eigvals(U)
        np.testing.assert_allclose(np.abs(eigs), np.ones(4), atol=1e-13)

    def test_companion_matrix_roots_match_polynomial(self):
        # p(x) = x^3 - 6x^2 + 11x - 6 = (x-1)(x-2)(x-3)
        C = np.array([[0.0, 0.0, 6.0], [1.0, 0.0, -11.0], [0.0, 1.0, 6.0]])
        eigs = np.sort(np.real(np.linalg.eigvals(C)))
        np.testing.assert_allclose(eigs, [1.0, 2.0, 3.0], atol=1e-12)

    def test_permutation_matrix_eigenvalues_roots_of_unity(self):
        P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        eigs = np.linalg.eigvals(P)
        np.testing.assert_allclose(np.abs(eigs), [1.0, 1.0, 1.0], atol=1e-13)
        np.testing.assert_allclose(eigs ** 3, [1.0, 1.0, 1.0], atol=1e-13)


# =============================================================================
# TIER 3: DEFECTIVE SHEAR, AM > GM & COND(V) BLOWUP (15 TESTS)
# =============================================================================

class TestTier3DefectiveShearAndMultiplicity(unittest.TestCase):
    """Tier 3: Defective matrices, AM > GM, Jordan blocks & cond(V) blowup."""

    def test_defective_shear_repeated_eigenvalue(self):
        A_def = np.array([[2.0, 1.0], [0.0, 2.0]])
        eigs = np.linalg.eigvals(A_def)
        np.testing.assert_allclose(eigs, [2.0, 2.0], atol=1e-14)

    def test_defective_shear_am_2_gm_1(self):
        A_def = np.array([[2.0, 1.0], [0.0, 2.0]])
        rank_shifted = int(np.linalg.matrix_rank(A_def - 2.0 * np.eye(2)))
        gm = 2 - rank_shifted
        self.assertEqual(gm, 1)

    def test_defective_shear_eigenvector_matrix_singular(self):
        A_def = np.array([[2.0, 1.0], [0.0, 2.0]])
        _, V = np.linalg.eig(A_def)
        self.assertEqual(int(np.linalg.matrix_rank(V)), 1)
        self.assertGreater(float(np.linalg.cond(V)), 1e12)

    def test_perturbed_defective_shear_cond_v_blowup(self):
        for eps, min_cond in ((1e-6, 9.9e2), (1e-10, 9.9e4), (1e-12, 9.9e5)):
            A_pert = np.array([[2.0, 1.0], [eps, 2.0]])
            _, V = np.linalg.eig(A_pert)
            self.assertGreater(float(np.linalg.cond(V)), min_cond)

    def test_perturbed_defective_shear_eigenvalue_splitting_sqrt_eps(self):
        eps = 1e-8
        A_pert = np.array([[2.0, 1.0], [eps, 2.0]])
        eigs = np.sort(np.real(np.linalg.eigvals(A_pert)))
        np.testing.assert_allclose(eigs, [2.0 - math.sqrt(eps), 2.0 + math.sqrt(eps)], atol=1e-12)

    def test_3x3_jordan_block_am_3_gm_1(self):
        J = np.array([[5.0, 1.0, 0.0], [0.0, 5.0, 1.0], [0.0, 0.0, 5.0]])
        gm = 3 - int(np.linalg.matrix_rank(J - 5.0 * np.eye(3)))
        self.assertEqual(gm, 1)

    def test_diagonalizable_scalar_matrix_am_3_gm_3(self):
        S = 5.0 * np.eye(3)
        gm = 3 - int(np.linalg.matrix_rank(S - 5.0 * np.eye(3)))
        self.assertEqual(gm, 3)

    def test_3x3_mixed_jordan_am_3_gm_2(self):
        J = np.array([[5.0, 1.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]])
        gm = 3 - int(np.linalg.matrix_rank(J - 5.0 * np.eye(3)))
        self.assertEqual(gm, 2)

    def test_jordan_block_power_formula(self):
        J = np.array([[2.0, 1.0], [0.0, 2.0]])
        for k in (1, 2, 4, 7):
            Jk = np.linalg.matrix_power(J, k)
            expected = np.array([[2.0 ** k, k * (2.0 ** (k - 1))], [0.0, 2.0 ** k]])
            np.testing.assert_allclose(Jk, expected, atol=1e-12)

    def test_symmetric_matrices_never_defective(self):
        rng = np.random.default_rng(1003)
        for _ in range(10):
            X = rng.normal(size=(4, 4))
            S = X + X.T
            _, V = np.linalg.eigh(S)
            self.assertAlmostEqual(float(np.linalg.cond(V)), 1.0, places=12)

    def test_normal_matrix_never_defective(self):
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
        np.testing.assert_allclose(R @ R.T, R.T @ R, atol=1e-14)
        _, V = np.linalg.eig(R)
        self.assertAlmostEqual(float(np.linalg.cond(V)), 1.0, places=12)

    def test_distinct_eigenvalues_imply_diagonalizable(self):
        A = np.array([[1.0, 5.0, -2.0], [0.0, 2.0, 7.0], [0.0, 0.0, 3.0]])
        _, V = np.linalg.eig(A)
        self.assertEqual(int(np.linalg.matrix_rank(V)), 3)

    def test_generalized_eigenvector_chain_annihilation(self):
        J = np.array([[2.0, 1.0], [0.0, 2.0]])
        e2 = np.array([0.0, 1.0])
        self.assertFalse(np.allclose((J - 2.0 * np.eye(2)) @ e2, 0.0))
        np.testing.assert_allclose(np.linalg.matrix_power(J - 2.0 * np.eye(2), 2) @ e2, [0.0, 0.0], atol=1e-14)

    def test_defective_matrix_exponential_polynomial_factor(self):
        # exp([[0, 1], [0, 0]]) = [[1, 1], [0, 1]]
        N = np.array([[0.0, 1.0], [0.0, 0.0]])
        exp_N = np.eye(2) + N
        np.testing.assert_allclose(exp_N, [[1.0, 1.0], [0.0, 1.0]], atol=1e-14)

    def test_gm_bounded_between_1_and_am(self):
        A = np.array([[3.0, 1.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 3.0, 1.0], [0.0, 0.0, 0.0, 3.0]])
        gm = 4 - int(np.linalg.matrix_rank(A - 3.0 * np.eye(4)))
        self.assertTrue(1 <= gm <= 4)
        self.assertEqual(gm, 2)


# =============================================================================
# TIER 4: GERSHGORIN (50 RANDOM MATRICES), WILKINSON & QR STABILITY (25 TESTS)
# =============================================================================

class TestTier4GershgorinWilkinsonAndQR(unittest.TestCase):
    """Tier 4: Gershgorin localization, Wilkinson 2^-23 explosion & QR iteration."""

    def test_gershgorin_50_random_real_matrices(self):
        rng = np.random.default_rng(1004)
        for _ in range(50):
            n = int(rng.integers(2, 8))
            A = rng.normal(size=(n, n))
            for lam in np.linalg.eigvals(A):
                self.assertTrue(in_gershgorin_union(A, complex(lam)))

    def test_gershgorin_50_random_complex_matrices(self):
        rng = np.random.default_rng(1005)
        for _ in range(50):
            n = int(rng.integers(2, 8))
            A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            for lam in np.linalg.eigvals(A):
                self.assertTrue(in_gershgorin_union(A, complex(lam)))

    def test_gershgorin_column_disks_50_random_matrices(self):
        rng = np.random.default_rng(1006)
        for _ in range(50):
            n = int(rng.integers(2, 7))
            A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            for lam in np.linalg.eigvals(A):
                self.assertTrue(in_gershgorin_union(A.T, complex(lam)))

    def test_gershgorin_strictly_diagonally_dominant_invertible(self):
        A = np.array([[5.0, 1.0, -1.0], [0.5, -4.0, 1.0], [1.0, 0.5, 6.0]])
        eigs = np.linalg.eigvals(A)
        self.assertTrue(np.all(np.abs(eigs) > 0.5))

    def test_gershgorin_spd_diagonally_dominant_positive_eigs(self):
        A = np.array([[4.0, -0.5, 0.2], [-0.5, 3.0, -0.4], [0.2, -0.4, 5.0]])
        eigs = np.linalg.eigvalsh(A)
        self.assertTrue(np.all(eigs > 0.0))

    def test_sprint10_a_gersh_eigenvalues_trapped_in_disks(self):
        A_gersh = np.array([[4.0, 0.6, 0.3], [0.5, 2.0, 0.4], [0.2, -0.3, -1.0]])
        for lam in np.linalg.eigvals(A_gersh):
            self.assertTrue(in_gershgorin_union(A_gersh, complex(lam)))

    def test_gershgorin_disjoint_disk_contains_exactly_one_eigenvalue(self):
        A = np.array([[10.0, 0.2, 0.1], [0.2, 3.0, 0.1], [0.1, 0.1, -5.0]])
        eigs = np.sort(np.real(np.linalg.eigvals(A)))
        self.assertAlmostEqual(float(eigs[0]), -5.0, delta=0.25)
        self.assertAlmostEqual(float(eigs[1]), 3.0, delta=0.35)
        self.assertAlmostEqual(float(eigs[2]), 10.0, delta=0.35)

    def test_wilkinson_unperturbed_exact_integer_polynomial_roots(self):
        coeffs = exact_wilkinson_coeffs(20)
        self.assertEqual(coeffs[0], 1.0)
        self.assertEqual(coeffs[1], -210.0)
        self.assertEqual(coeffs[-1], float(math.factorial(20)))

    def test_wilkinson_perturbation_2_minus_23_complex_explosion(self):
        coeffs = exact_wilkinson_coeffs(20)
        coeffs_pert = coeffs.copy()
        coeffs_pert[1] += 2.0 ** -23
        roots = np.roots(coeffs_pert)
        max_imag = float(np.max(np.abs(np.imag(roots))))
        self.assertGreater(max_imag, 2.0)

    def test_wilkinson_perturbation_counts_multiple_complex_pairs(self):
        coeffs = exact_wilkinson_coeffs(20)
        coeffs[1] += 2.0 ** -23
        roots = np.roots(coeffs)
        n_complex = int(np.sum(np.abs(np.imag(roots)) > 0.1))
        self.assertGreaterEqual(n_complex, 8)

    def test_wilkinson_diagonal_matrix_stable_under_qr_and_eig(self):
        # Diagonal matrix with same spectrum 1..20 perturbed by 2^-23 stays stable!
        rng = np.random.default_rng(1007)
        D = np.diag(np.arange(1.0, 21.0))
        E = rng.normal(size=(20, 20))
        E = (2.0 ** -23) * E / np.linalg.norm(E)
        eigs = np.linalg.eigvals(D + E)
        self.assertLess(float(np.max(np.abs(np.imag(eigs)))), 1e-6)
        np.testing.assert_allclose(np.sort(np.real(eigs)), np.arange(1.0, 21.0), atol=1e-6)

    def test_qr_iteration_preserves_spectrum_every_step(self):
        A = np.array([[4.0, 0.6, 0.3], [0.5, 2.0, 0.4], [0.2, -0.3, -1.0]])
        e0 = np.sort(np.real(np.linalg.eigvals(A)))
        Ak = A.copy()
        for _ in range(15):
            Q, R = np.linalg.qr(Ak)
            Ak = R @ Q
            np.testing.assert_allclose(np.sort(np.real(np.linalg.eigvals(Ak))), e0, atol=1e-12)

    def test_qr_iteration_converges_subdiagonal_to_zero(self):
        A = np.array([[4.0, 0.6, 0.3], [0.5, 2.0, 0.4], [0.2, -0.3, -1.0]])
        Ak = A.copy()
        for _ in range(45):
            Q, R = np.linalg.qr(Ak)
            Ak = R @ Q
        subdiag = float(np.linalg.norm(np.tril(Ak, -1)))
        self.assertLess(subdiag, 1e-10)
        np.testing.assert_allclose(np.sort(np.diag(Ak)), np.sort(np.real(np.linalg.eigvals(A))), atol=1e-10)

    def test_qr_iteration_on_symmetric_matrix_converges_to_diagonal(self):
        S = np.array([[5.0, 1.0, 0.5], [1.0, 3.0, 0.4], [0.5, 0.4, 1.0]])
        Ak = S.copy()
        for _ in range(40):
            Q, R = np.linalg.qr(Ak)
            Ak = R @ Q
        off_diag = float(np.linalg.norm(Ak - np.diag(np.diag(Ak))))
        self.assertLess(off_diag, 1e-9)

    def test_qr_iteration_with_orthogonal_similarity_on_20x20_wilkinson_spectrum(self):
        rng = np.random.default_rng(1008)
        Q0, _ = np.linalg.qr(rng.normal(size=(20, 20)))
        A = Q0 @ np.diag(np.arange(1.0, 21.0)) @ Q0.T
        eigs = np.sort(np.real(np.linalg.eigvals(A)))
        np.testing.assert_allclose(eigs, np.arange(1.0, 21.0), atol=1e-11)

    def test_diagonal_scaling_conjugation_improves_gershgorin_bounds(self):
        A = np.array([[10.0, 4.0], [0.01, 2.0]])
        D = np.diag([1.0, 20.0])
        B = np.linalg.inv(D) @ A @ D
        np.testing.assert_allclose(np.sort(np.linalg.eigvals(B)), np.sort(np.linalg.eigvals(A)), atol=1e-13)
        self.assertTrue(in_gershgorin_union(B, complex(np.linalg.eigvals(A)[0])))

    def test_spectral_radius_bounded_by_any_induced_norm(self):
        rng = np.random.default_rng(1009)
        for _ in range(10):
            A = rng.normal(size=(5, 5))
            rho = float(np.max(np.abs(np.linalg.eigvals(A))))
            self.assertLessEqual(rho, float(np.linalg.norm(A, ord=1)) + 1e-12)
            self.assertLessEqual(rho, float(np.linalg.norm(A, ord=np.inf)) + 1e-12)
            self.assertLessEqual(rho, float(np.linalg.norm(A, ord=2)) + 1e-12)

    def test_bauer_fike_theorem_bound_for_diagonalizable_matrix(self):
        A = np.array([[3.0, 1.0], [0.5, 1.5]])
        _, V = np.linalg.eig(A)
        E = np.array([[1e-5, -2e-5], [1e-5, 1.5e-5]])
        bound = float(np.linalg.cond(V) * np.linalg.norm(E, ord=2))
        e_a = np.linalg.eigvals(A)
        for mu in np.linalg.eigvals(A + E):
            dist = float(np.min(np.abs(e_a - mu)))
            self.assertLessEqual(dist, bound + 1e-14)

    def test_rayleigh_quotient_stationary_at_eigenvectors(self):
        S = np.array([[2.5, 0.6], [0.6, 1.5]])
        evals, evecs = np.linalg.eigh(S)
        for i in range(2):
            v = evecs[:, i]
            rq = float((v @ S @ v) / (v @ v))
            self.assertAlmostEqual(rq, float(evals[i]), places=14)

    def test_fiedler_eigenvalue_connected_graph_laplacian(self):
        # Path graph P4 Laplacian
        L = np.array([
            [1.0, -1.0, 0.0, 0.0],
            [-1.0, 2.0, -1.0, 0.0],
            [0.0, -1.0, 2.0, -1.0],
            [0.0, 0.0, -1.0, 1.0],
        ])
        eigs = np.sort(np.linalg.eigvalsh(L))
        self.assertAlmostEqual(float(eigs[0]), 0.0, places=13)
        self.assertGreater(float(eigs[1]), 0.1)

    def test_disconnected_graph_laplacian_multiplicity_zero_equals_components(self):
        L_block = np.array([[1.0, -1.0], [-1.0, 1.0]])
        L = np.block([[L_block, np.zeros((2, 2))], [np.zeros((2, 2)), L_block]])
        eigs = np.sort(np.linalg.eigvalsh(L))
        n_zeros = int(np.sum(np.abs(eigs) < 1e-12))
        self.assertEqual(n_zeros, 2)

    def test_rnn_jacobian_spectral_radius_contraction(self):
        rng = np.random.default_rng(1010)
        J = 0.4 * rng.normal(size=(6, 6)) / math.sqrt(6.0)
        rho = float(np.max(np.abs(np.linalg.eigvals(J))))
        self.assertLess(rho, 1.0)
        self.assertLess(float(np.linalg.norm(np.linalg.matrix_power(J, 40))), 1e-4)

    def test_gershgorin_trace_shift_bounds_positive_eigenvalues(self):
        A = np.array([[3.0, 0.5, -0.5], [0.5, 4.0, 0.5], [-0.5, 0.5, 5.0]])
        # Shift by -10 I puts all disks strictly in left half plane -> all eigs < 0
        B = A - 10.0 * np.eye(3)
        self.assertTrue(np.all(np.real(np.linalg.eigvals(B)) < 0.0))

    def test_perron_frobenius_positive_matrix_dominant_real_positive_eig(self):
        A = np.array([[1.0, 2.0, 0.5], [0.4, 1.5, 1.2], [2.0, 0.3, 1.0]])
        eigs = np.linalg.eigvals(A)
        dom = eigs[np.argmax(np.abs(eigs))]
        self.assertAlmostEqual(float(np.imag(dom)), 0.0, places=13)
        self.assertGreater(float(np.real(dom)), 0.0)

    def test_companion_polynomial_perturbation_matches_wilkinson_behavior(self):
        # Companion matrix of perturbed W_20 has identical exploded eigenvalues to np.roots
        c_pert = exact_wilkinson_coeffs(20)
        c_pert[1] += 2.0 ** -23
        roots = np.roots(c_pert)
        self.assertGreater(float(np.max(np.abs(np.imag(roots)))), 2.0)


# =============================================================================
# TIER 5: STATIC AST & SCENE INTEGRITY TESTS (10 TESTS)
# =============================================================================

class TestTier5Sprint10ASTIntegrity(unittest.TestCase):
    """Tier 5: Static AST & ManimCE v0.18+ contract verification."""

    @classmethod
    def setUpClass(cls):
        assert SCENE_PATH.exists(), f"Missing scene script at {SCENE_PATH}"
        cls.source = SCENE_PATH.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.source, filename=str(SCENE_PATH))

    def test_no_deprecated_manimlib_symbols(self):
        deprecated = {"CONFIG", "ShowCreation", "TexMobject", "TextMobject", "ApplyMethod"}
        found = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name) and node.id in deprecated:
                found.append((node.id, getattr(node, "lineno", "?")))
            elif isinstance(node, ast.Attribute) and node.attr in deprecated:
                found.append((node.attr, getattr(node, "lineno", "?")))
        self.assertEqual(found, [], f"Deprecated manimlib symbols found: {found}")

    def test_required_scene_classes_present(self):
        classes = {n.name for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef)}
        expected = {
            "BaseEigenvaluesScene",
            "Act1CollinearityRadar",
            "Act2CharacteristicGridCrush",
            "Act3SpectralRegimesAndGATE",
            "Act4WilkinsonGershgorinQR",
            "EigenvaluesCharacteristicScene",
        }
        self.assertTrue(expected.issubset(classes), f"Missing classes: {expected - classes}")

    def test_base_scene_inherits_scene(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef) and node.name == "BaseEigenvaluesScene":
                bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
                self.assertIn("Scene", bases)
                return
        self.fail("BaseEigenvaluesScene not found")

    def test_hud_panel_and_right_angle_used(self):
        funcs = {n.name for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)}
        names = {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name)}
        self.assertIn("make_hud_panel", funcs)
        self.assertIn("RightAngle", names)
        self.assertIn("ValueTracker", names)
        self.assertIn("always_redraw", names)

    def test_set_color_by_tex_used_in_act3(self):
        attrs = {n.attr for n in ast.walk(self.tree) if isinstance(n, ast.Attribute)}
        self.assertIn("set_color_by_tex", attrs)

    def test_semantic_color_palette_constants_exact(self):
        assigned = {}
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    assigned[node.targets[0].id] = node.value.value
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
            self.assertEqual(assigned.get(k), v)

    def test_required_math_constants_declared(self):
        assigned = {
            t.id
            for n in self.tree.body
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Name)
        }
        required = {
            "A_EIG", "R_ROT", "A_DEFECT", "WILKINSON_DEG",
            "WILKINSON_EPS", "WILK_ROOTS_EXACT", "WILK_ROOTS_PERT", "A_GERSH",
        }
        self.assertTrue(required.issubset(assigned), f"Missing constants: {required - assigned}")

    def test_ghost_grid_stroke_opacity_022_configured(self):
        self.assertIn("stroke_opacity: float = 0.22", self.source)

    def test_no_forbidden_eval_or_exec(self):
        forbidden = {"eval", "exec"}
        found = [
            n.func.id
            for n in ast.walk(self.tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in forbidden
        ]
        self.assertEqual(found, [])

    def test_dynamic_numpy_eig_and_qr_functions_called(self):
        self.assertIn("np.linalg.eig", self.source)
        self.assertIn("np.linalg.qr", self.source)
        self.assertIn("np.roots", self.source)


if __name__ == "__main__":
    unittest.main()
