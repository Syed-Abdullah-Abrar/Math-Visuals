#!/usr/bin/env python3
r"""
Sprint 9 E2E Invariant Test Suite: Determinants, A = LU, Block Matrices & slogdet
==================================================================================
Curriculum: Linear Algebra (Geometric Foundations & AI/Systems Invariants)
References:
    - MML §4.1 (Determinants)
    - Murphy PML §7.3.2-7.3.5, §7.6.1 (Determinants, LU, Schur Complement, Woodbury)
    - ILA Ch. 7, Kreyszig §7.6-7.7, B.S. Grewal Ch. 2

Execution:
    /home/uni-kernel/dev/math_cs/.venv/bin/pytest tests/test_sprint09_invariants.py -v
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import lu


REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_09_determinants_lu_blocks" / "scene_determinants_lu_blocks.py"


def permutation_parity_from_matrix(P: np.ndarray) -> int:
    """Compute sign (-1)^swaps of a permutation matrix via cycle decomposition."""
    n = P.shape[0]
    perm = [int(np.argmax(P[i, :])) for i in range(n)]
    visited = [False] * n
    swaps = 0
    for i in range(n):
        if not visited[i]:
            cycle_len = 0
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = perm[cur]
                cycle_len += 1
            swaps += max(0, cycle_len - 1)
    return -1 if (swaps % 2 == 1) else 1


# =============================================================================
# TIER 1: DETERMINANT AXIOMS & ALGEBRAIC INVARIANTS (25 TESTS)
# =============================================================================

class TestTier1DeterminantAxioms(unittest.TestCase):
    """Tier 1: Core determinant invariants across dimensions 2..6."""

    def setUp(self):
        self.rng = np.random.default_rng(901)

    def test_identity_determinant_is_one(self):
        for n in range(1, 8):
            self.assertAlmostEqual(float(np.linalg.det(np.eye(n))), 1.0, places=14)

    def test_multiplicativity_2x2(self):
        for _ in range(10):
            A = self.rng.normal(size=(2, 2))
            B = self.rng.normal(size=(2, 2))
            self.assertAlmostEqual(
                float(np.linalg.det(A @ B)),
                float(np.linalg.det(A) * np.linalg.det(B)),
                places=12,
            )

    def test_multiplicativity_3x3_to_5x5(self):
        for n in (3, 4, 5):
            A = self.rng.normal(size=(n, n))
            B = self.rng.normal(size=(n, n))
            self.assertAlmostEqual(
                float(np.linalg.det(A @ B)),
                float(np.linalg.det(A) * np.linalg.det(B)),
                places=11,
            )

    def test_transpose_invariance(self):
        for n in range(2, 7):
            A = self.rng.normal(size=(n, n))
            self.assertAlmostEqual(float(np.linalg.det(A.T)), float(np.linalg.det(A)), places=12)

    def test_scalar_scaling_power_n(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            for c in (-2.5, -1.0, 0.0, 0.5, 3.0):
                self.assertAlmostEqual(
                    float(np.linalg.det(c * A)),
                    float((c ** n) * np.linalg.det(A)),
                    places=10,
                )

    def test_inverse_determinant_reciprocal(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n)) + 2.0 * np.eye(n)
            self.assertAlmostEqual(
                float(np.linalg.det(np.linalg.inv(A))),
                1.0 / float(np.linalg.det(A)),
                places=12,
            )

    def test_adjugate_determinant_power_n_minus_1(self):
        for n in (2, 3, 4):
            A = self.rng.normal(size=(n, n)) + 3.0 * np.eye(n)
            adj = np.linalg.det(A) * np.linalg.inv(A)
            self.assertAlmostEqual(
                float(np.linalg.det(adj)),
                float(np.linalg.det(A) ** (n - 1)),
                places=9,
            )

    def test_row_swap_flips_sign(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            B = A.copy()
            B[[0, n - 1]] = B[[n - 1, 0]]
            self.assertAlmostEqual(float(np.linalg.det(B)), -float(np.linalg.det(A)), places=12)

    def test_row_shear_preserves_determinant(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            B = A.copy()
            B[1] = B[1] + 2.75 * B[0]
            self.assertAlmostEqual(float(np.linalg.det(B)), float(np.linalg.det(A)), places=12)

    def test_column_shear_preserves_determinant(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            B = A.copy()
            B[:, 0] = B[:, 0] - 1.8 * B[:, 1]
            self.assertAlmostEqual(float(np.linalg.det(B)), float(np.linalg.det(A)), places=12)

    def test_identical_rows_give_zero_determinant(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            A[1] = A[0]
            self.assertAlmostEqual(float(np.linalg.det(A)), 0.0, places=12)

    def test_proportional_columns_give_zero_determinant(self):
        for n in (2, 3, 4):
            A = self.rng.normal(size=(n, n))
            A[:, -1] = -3.2 * A[:, 0]
            self.assertAlmostEqual(float(np.linalg.det(A)), 0.0, places=12)

    def test_multilinearity_in_first_column(self):
        A1 = self.rng.normal(size=(3, 3))
        u = self.rng.normal(size=3)
        v = self.rng.normal(size=3)
        A_u = A1.copy()
        A_u[:, 0] = u
        A_v = A1.copy()
        A_v[:, 0] = v
        A_sum = A1.copy()
        A_sum[:, 0] = 2.0 * u - 3.0 * v
        self.assertAlmostEqual(
            float(np.linalg.det(A_sum)),
            2.0 * float(np.linalg.det(A_u)) - 3.0 * float(np.linalg.det(A_v)),
            places=12,
        )

    def test_similarity_invariance(self):
        for n in (2, 3, 4):
            A = self.rng.normal(size=(n, n))
            P = self.rng.normal(size=(n, n)) + 2.5 * np.eye(n)
            B = np.linalg.inv(P) @ A @ P
            self.assertAlmostEqual(float(np.linalg.det(B)), float(np.linalg.det(A)), places=11)

    def test_orthogonal_matrix_unit_det_magnitude(self):
        for n in (2, 3, 4, 5):
            M = self.rng.normal(size=(n, n))
            Q, _ = np.linalg.qr(M)
            self.assertAlmostEqual(abs(float(np.linalg.det(Q))), 1.0, places=13)

    def test_sprint9_act1_shear_matrix(self):
        A_shear = np.array([[1.0, 1.5], [0.0, 1.0]])
        self.assertAlmostEqual(float(np.linalg.det(A_shear)), 1.0, places=14)

    def test_sprint9_act1_scale_shear_matrix(self):
        A_scale = np.array([[2.0, 0.8], [0.4, 1.5]])
        self.assertAlmostEqual(float(np.linalg.det(A_scale)), 2.68, places=14)

    def test_sprint9_act1_reflection_matrix(self):
        A_refl = np.array([[0.0, 1.0], [1.0, 0.0]])
        self.assertAlmostEqual(float(np.linalg.det(A_refl)), -1.0, places=14)

    def test_2d_cross_product_equals_determinant(self):
        for _ in range(10):
            a = self.rng.normal(size=2)
            b = self.rng.normal(size=2)
            M = np.column_stack([a, b])
            cross_2d = a[0] * b[1] - a[1] * b[0]
            self.assertAlmostEqual(float(np.linalg.det(M)), float(cross_2d), places=13)

    def test_3d_scalar_triple_product_equals_determinant(self):
        for _ in range(10):
            a, b, c = self.rng.normal(size=(3, 3))
            M = np.column_stack([a, b, c])
            triple = float(np.dot(a, np.cross(b, c)))
            self.assertAlmostEqual(float(np.linalg.det(M)), triple, places=12)

    def test_diagonal_matrix_det_product(self):
        d = np.array([1.5, -2.0, 0.5, 4.0, -0.25])
        self.assertAlmostEqual(float(np.linalg.det(np.diag(d))), float(np.prod(d)), places=14)

    def test_upper_triangular_det_ignores_off_diagonals(self):
        U = np.triu(self.rng.normal(size=(5, 5)))
        self.assertAlmostEqual(float(np.linalg.det(U)), float(np.prod(np.diag(U))), places=12)

    def test_lower_triangular_det_ignores_off_diagonals(self):
        L = np.tril(self.rng.normal(size=(5, 5)))
        self.assertAlmostEqual(float(np.linalg.det(L)), float(np.prod(np.diag(L))), places=12)

    def test_sylvester_determinant_identity_ab_ba(self):
        A = self.rng.normal(size=(4, 2))
        B = self.rng.normal(size=(2, 4))
        lhs = float(np.linalg.det(np.eye(4) + A @ B))
        rhs = float(np.linalg.det(np.eye(2) + B @ A))
        self.assertAlmostEqual(lhs, rhs, places=12)

    def test_product_of_eigenvalues_equals_determinant(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            eigs = np.linalg.eigvals(A)
            self.assertAlmostEqual(float(np.real(np.prod(eigs))), float(np.linalg.det(A)), places=11)


# =============================================================================
# TIER 2: PLU DECOMPOSITION, TRIANGULAR SHEARS & SINGULAR COLLAPSE (20 TESTS)
# =============================================================================

class TestTier2PLUAndVolumeDecomposition(unittest.TestCase):
    """Tier 2: PLU factorization A = P L U and geometric volume invariants."""

    def setUp(self):
        self.rng = np.random.default_rng(902)

    def test_lu_reconstruction_pa_equals_lu(self):
        for n in (2, 3, 4, 5, 6):
            A = self.rng.normal(size=(n, n))
            P, L, U = lu(A)
            np.testing.assert_allclose(A, P @ L @ U, atol=1e-12)

    def test_unit_lower_triangular_l_has_det_one(self):
        for n in (2, 3, 4, 5, 6, 8):
            A = self.rng.normal(size=(n, n))
            _, L, _ = lu(A)
            np.testing.assert_allclose(np.diag(L), np.ones(n), atol=1e-14)
            self.assertAlmostEqual(float(np.linalg.det(L)), 1.0, places=13)

    def test_plu_det_equals_det_p_times_prod_u_diag(self):
        for n in (2, 3, 4, 5, 6, 7):
            for _ in range(3):
                A = self.rng.normal(size=(n, n))
                P, L, U = lu(A)
                det_plu = float(np.linalg.det(P) * np.prod(np.diag(U)))
                self.assertAlmostEqual(det_plu, float(np.linalg.det(A)), places=11)

    def test_permutation_parity_matches_det_p(self):
        for n in (3, 4, 5, 6):
            A = self.rng.normal(size=(n, n))
            P, _, _ = lu(A)
            parity = permutation_parity_from_matrix(P)
            self.assertAlmostEqual(float(np.linalg.det(P)), float(parity), places=14)

    def test_sprint9_act2_exact_a_lu_no_pivoting(self):
        L_3D = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.35, -0.4, 1.0]])
        U_3D = np.array([[1.5, 0.5, 0.25], [0.0, 1.2, 0.35], [0.0, 0.0, 1.4]])
        A_3D = L_3D @ U_3D
        P, L, U = lu(A_3D)
        np.testing.assert_allclose(P, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(L, L_3D, atol=1e-14)
        np.testing.assert_allclose(U, U_3D, atol=1e-14)
        self.assertAlmostEqual(float(np.linalg.det(A_3D)), 2.52, places=13)

    def test_sprint9_act2_rank2_pancake_collapse(self):
        L_3D = np.array([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.35, -0.4, 1.0]])
        U_sing = np.array([[1.5, 0.5, 0.25], [0.0, 1.2, 0.35], [0.0, 0.0, 0.0]])
        A_sing = L_3D @ U_sing
        self.assertAlmostEqual(float(np.linalg.det(A_sing)), 0.0, places=14)
        self.assertEqual(int(np.linalg.matrix_rank(A_sing)), 2)

    def test_qr_r_diagonal_product_matches_abs_det(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            Q, R = np.linalg.qr(A)
            self.assertAlmostEqual(
                abs(float(np.linalg.det(A))),
                abs(float(np.prod(np.diag(R)))),
                places=11,
            )

    def test_cholesky_l_diagonal_square_matches_spd_det(self):
        for n in (2, 3, 4, 5):
            X = self.rng.normal(size=(n, n))
            S = X.T @ X + 0.5 * np.eye(n)
            L = np.linalg.cholesky(S)
            self.assertAlmostEqual(float(np.linalg.det(S)), float(np.prod(np.diag(L)) ** 2), places=11)

    def test_swap_requiring_pivoting_matrix(self):
        A = np.array([[0.0, 2.0, 1.0], [3.0, 1.0, 0.0], [1.0, 0.0, 4.0]])
        P, L, U = lu(A)
        self.assertFalse(np.allclose(P, np.eye(3)))
        det_plu = float(np.linalg.det(P) * np.prod(np.diag(U)))
        self.assertAlmostEqual(det_plu, float(np.linalg.det(A)), places=12)

    def test_singular_rank1_matrix_lu_zero_pivot(self):
        u = np.array([1.0, -2.0, 3.0, 0.5])
        v = np.array([2.0, 1.0, -1.0, 4.0])
        A = np.outer(u, v)
        _, _, U = lu(A)
        self.assertEqual(int(np.linalg.matrix_rank(A)), 1)
        self.assertAlmostEqual(float(np.linalg.det(A)), 0.0, places=13)
        self.assertLess(abs(float(np.prod(np.diag(U)))), 1e-13)

    def test_elementary_shear_sequence_det_one(self):
        L = np.eye(4)
        for i in range(4):
            for j in range(i):
                L[i, j] = self.rng.uniform(-3.0, 3.0)
        self.assertAlmostEqual(float(np.linalg.det(L)), 1.0, places=14)

    def test_3d_reflection_across_plane_det_minus_one(self):
        n = np.array([1.0, 2.0, -2.0]) / 3.0
        H = np.eye(3) - 2.0 * np.outer(n, n)
        self.assertAlmostEqual(float(np.linalg.det(H)), -1.0, places=13)

    def test_even_number_of_reflections_preserves_orientation(self):
        u1 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
        u2 = np.array([0.0, 1.0, 1.0]) / math.sqrt(2.0)
        H1 = np.eye(3) - 2.0 * np.outer(u1, u1)
        H2 = np.eye(3) - 2.0 * np.outer(u2, u2)
        self.assertAlmostEqual(float(np.linalg.det(H2 @ H1)), 1.0, places=13)

    def test_volume_additivity_under_column_perturbation(self):
        A = np.array([[1.5, 0.4, 0.2], [0.1, 1.2, 0.3], [0.0, 0.2, 1.4]])
        # Adding a linear combination of cols 0 and 1 to col 2 preserves det
        B = A.copy()
        B[:, 2] += 2.5 * B[:, 0] - 1.7 * B[:, 1]
        self.assertAlmostEqual(float(np.linalg.det(B)), float(np.linalg.det(A)), places=13)

    def test_hadamard_inequality_bound(self):
        for n in (2, 3, 4, 5):
            A = self.rng.normal(size=(n, n))
            col_norm_prod = float(np.prod(np.linalg.norm(A, axis=0)))
            self.assertLessEqual(abs(float(np.linalg.det(A))), col_norm_prod + 1e-12)

    def test_vandermonde_determinant_formula(self):
        x = np.array([1.0, 2.0, 4.0, 7.0])
        V = np.vander(x, increasing=True)
        expected = 1.0
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                expected *= (x[j] - x[i])
        self.assertAlmostEqual(float(np.linalg.det(V)), expected, places=9)

    def test_lu_determinant_matches_with_explicit_row_swaps(self):
        A = np.array([[0.0, 0.0, 1.0], [0.0, 2.0, 0.0], [3.0, 0.0, 0.0]])
        P, L, U = lu(A)
        self.assertAlmostEqual(float(np.linalg.det(P)), -1.0, places=14)
        self.assertAlmostEqual(float(np.linalg.det(P) * np.prod(np.diag(U))), -6.0, places=13)

    def test_zero_row_forces_zero_determinant_and_zero_pivot(self):
        A = self.rng.normal(size=(4, 4))
        A[2, :] = 0.0
        _, _, U = lu(A)
        self.assertAlmostEqual(float(np.linalg.det(A)), 0.0, places=14)
        self.assertAlmostEqual(float(np.prod(np.diag(U))), 0.0, places=13)

    def test_complex_unitary_matrix_det_unit_modulus(self):
        Z = self.rng.normal(size=(4, 4)) + 1j * self.rng.normal(size=(4, 4))
        Q, _ = np.linalg.qr(Z)
        self.assertAlmostEqual(abs(complex(np.linalg.det(Q))), 1.0, places=13)

    def test_block_permutation_sign_4x4(self):
        P = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
        ])
        # 4-cycle has 3 swaps -> det = -1
        self.assertEqual(permutation_parity_from_matrix(P), -1)
        self.assertAlmostEqual(float(np.linalg.det(P)), -1.0, places=14)


# =============================================================================
# TIER 3: BLOCK MATRICES, SCHUR COMPLEMENT & MATRIX DETERMINANT LEMMA (20 TESTS)
# =============================================================================

class TestTier3BlockSchurAndLemma(unittest.TestCase):
    """Tier 3: Block determinants, Schur complement, Woodbury & Matrix Det Lemma."""

    def setUp(self):
        self.rng = np.random.default_rng(903)

    def test_block_upper_triangular_determinant(self):
        A = self.rng.normal(size=(3, 3))
        B = self.rng.normal(size=(3, 2))
        D = self.rng.normal(size=(2, 2))
        M = np.block([[A, B], [np.zeros((2, 3)), D]])
        self.assertAlmostEqual(float(np.linalg.det(M)), float(np.linalg.det(A) * np.linalg.det(D)), places=11)

    def test_block_lower_triangular_determinant(self):
        A = self.rng.normal(size=(2, 2))
        C = self.rng.normal(size=(4, 2))
        D = self.rng.normal(size=(4, 4))
        M = np.block([[A, np.zeros((2, 4))], [C, D]])
        self.assertAlmostEqual(float(np.linalg.det(M)), float(np.linalg.det(A) * np.linalg.det(D)), places=11)

    def test_schur_complement_wrt_a_random_sizes(self):
        for p, q in ((2, 2), (3, 2), (2, 4), (4, 3)):
            A = self.rng.normal(size=(p, p)) + 3.0 * np.eye(p)
            B = self.rng.normal(size=(p, q))
            C = self.rng.normal(size=(q, p))
            D = self.rng.normal(size=(q, q))
            M = np.block([[A, B], [C, D]])
            S_A = D - C @ np.linalg.solve(A, B)
            self.assertAlmostEqual(
                float(np.linalg.det(M)),
                float(np.linalg.det(A) * np.linalg.det(S_A)),
                places=10,
            )

    def test_schur_complement_wrt_d_symmetry(self):
        for p, q in ((2, 3), (3, 3), (4, 2)):
            A = self.rng.normal(size=(p, p))
            B = self.rng.normal(size=(p, q))
            C = self.rng.normal(size=(q, p))
            D = self.rng.normal(size=(q, q)) + 3.0 * np.eye(q)
            M = np.block([[A, B], [C, D]])
            S_D = A - B @ np.linalg.solve(D, C)
            self.assertAlmostEqual(
                float(np.linalg.det(M)),
                float(np.linalg.det(D) * np.linalg.det(S_D)),
                places=10,
            )

    def test_sprint9_act3_exact_block_matrix(self):
        A_blk = np.array([[2.0, 0.0], [0.0, 3.0]])
        B_blk = np.array([[1.0, 1.0], [0.0, 1.0]])
        C_blk = np.array([[1.0, 0.0], [1.0, 1.0]])
        D_blk = np.array([[3.0, 1.0], [1.0, 2.0]])
        M_blk = np.block([[A_blk, B_blk], [C_blk, D_blk]])
        S = D_blk - C_blk @ np.linalg.inv(A_blk) @ B_blk
        self.assertAlmostEqual(
            float(np.linalg.det(M_blk)),
            float(np.linalg.det(A_blk) * np.linalg.det(S)),
            places=12,
        )

    def test_schur_complement_spd_mvn_conditional_covariance(self):
        X = self.rng.normal(size=(6, 6))
        Sigma = X.T @ X + 0.5 * np.eye(6)
        S11, S12, S21, S22 = Sigma[:3, :3], Sigma[:3, 3:], Sigma[3:, :3], Sigma[3:, 3:]
        S_cond = S22 - S21 @ np.linalg.solve(S11, S12)
        np.testing.assert_allclose(S_cond, S_cond.T, atol=1e-12)
        eigs = np.linalg.eigvalsh(S_cond)
        self.assertTrue(np.all(eigs > 0.0))
        self.assertAlmostEqual(
            float(np.linalg.det(Sigma)),
            float(np.linalg.det(S11) * np.linalg.det(S_cond)),
            places=9,
        )

    def test_block_inverse_via_schur_complement(self):
        A = self.rng.normal(size=(2, 2)) + 3.0 * np.eye(2)
        B = self.rng.normal(size=(2, 2))
        C = self.rng.normal(size=(2, 2))
        D = self.rng.normal(size=(2, 2)) + 3.0 * np.eye(2)
        M = np.block([[A, B], [C, D]])
        S = D - C @ np.linalg.inv(A) @ B
        S_inv = np.linalg.inv(S)
        A_inv = np.linalg.inv(A)
        top_left = A_inv + A_inv @ B @ S_inv @ C @ A_inv
        top_right = -A_inv @ B @ S_inv
        bot_left = -S_inv @ C @ A_inv
        bot_right = S_inv
        M_inv_schur = np.block([[top_left, top_right], [bot_left, bot_right]])
        np.testing.assert_allclose(M_inv_schur, np.linalg.inv(M), atol=1e-12)

    def test_matrix_determinant_lemma_rank1_identity(self):
        for n in (2, 3, 5, 8):
            A = self.rng.normal(size=(n, n)) + 4.0 * np.eye(n)
            u = self.rng.normal(size=n)
            v = self.rng.normal(size=n)
            lhs = float(np.linalg.det(A + np.outer(u, v)))
            rhs = float(np.linalg.det(A) * (1.0 + v @ np.linalg.solve(A, u)))
            self.assertAlmostEqual(lhs, rhs, places=10)

    def test_matrix_determinant_lemma_identity_base(self):
        for n in (2, 4, 7):
            u = self.rng.normal(size=n)
            v = self.rng.normal(size=n)
            lhs = float(np.linalg.det(np.eye(n) + np.outer(u, v)))
            rhs = 1.0 + float(np.dot(u, v))
            self.assertAlmostEqual(lhs, rhs, places=12)

    def test_matrix_determinant_lemma_rank1_singularity_pole(self):
        A = np.array([[2.0, 0.5], [0.5, 3.0]])
        u = np.array([1.0, -1.0])
        w = np.linalg.solve(A, u)
        # Pick v such that v^T A^-1 u = -1
        v = -w / float(np.dot(w, w))
        self.assertAlmostEqual(1.0 + float(np.dot(v, w)), 0.0, places=14)
        self.assertAlmostEqual(float(np.linalg.det(A + np.outer(u, v))), 0.0, places=13)

    def test_generalized_matrix_determinant_lemma_rank_k(self):
        n, k = 6, 3
        A = self.rng.normal(size=(n, n)) + 4.0 * np.eye(n)
        U = self.rng.normal(size=(n, k))
        V = self.rng.normal(size=(k, n))
        C = self.rng.normal(size=(k, k)) + 3.0 * np.eye(k)
        lhs = float(np.linalg.det(A + U @ C @ V))
        C_inv = np.linalg.inv(C)
        A_inv_U = np.linalg.solve(A, U)
        rhs = float(np.linalg.det(C_inv + V @ A_inv_U) * np.linalg.det(C) * np.linalg.det(A))
        self.assertAlmostEqual(lhs, rhs, places=8)

    def test_woodbury_matrix_identity_low_rank_inverse(self):
        n, k = 6, 2
        A = self.rng.normal(size=(n, n)) + 4.0 * np.eye(n)
        U = self.rng.normal(size=(n, k))
        C = self.rng.normal(size=(k, k)) + 3.0 * np.eye(k)
        V = self.rng.normal(size=(k, n))
        A_inv = np.linalg.inv(A)
        C_inv = np.linalg.inv(C)
        inner_inv = np.linalg.inv(C_inv + V @ A_inv @ U)
        woodbury_inv = A_inv - A_inv @ U @ inner_inv @ V @ A_inv
        direct_inv = np.linalg.inv(A + U @ C @ V)
        np.testing.assert_allclose(woodbury_inv, direct_inv, atol=1e-12)

    def test_sherman_morrison_rank1_inverse(self):
        n = 5
        A = self.rng.normal(size=(n, n)) + 4.0 * np.eye(n)
        u = self.rng.normal(size=n)
        v = self.rng.normal(size=n)
        A_inv = np.linalg.inv(A)
        denom = 1.0 + float(v @ A_inv @ u)
        sm_inv = A_inv - np.outer(A_inv @ u, v @ A_inv) / denom
        np.testing.assert_allclose(sm_inv, np.linalg.inv(A + np.outer(u, v)), atol=1e-12)

    def test_sprint9_act3_lemma_example(self):
        A_lem = np.array([[1.5, 0.3], [0.2, 1.2]])
        u_lem = np.array([0.8, 0.6])
        v_lem = np.array([0.7, 0.5])
        lhs = float(np.linalg.det(A_lem + np.outer(u_lem, v_lem)))
        rhs = float(np.linalg.det(A_lem) * (1.0 + v_lem @ np.linalg.solve(A_lem, u_lem)))
        self.assertAlmostEqual(lhs, rhs, places=13)

    def test_block_anti_diagonal_swap_sign(self):
        B = self.rng.normal(size=(2, 2))
        C = self.rng.normal(size=(2, 2))
        M = np.block([[np.zeros((2, 2)), B], [C, np.zeros((2, 2))]])
        # Swapping 2 rows across 2x2 blocks gives (-1)^(2*2) = +1
        self.assertAlmostEqual(float(np.linalg.det(M)), float(np.linalg.det(B) * np.linalg.det(C)), places=12)

    def test_block_anti_diagonal_odd_size_sign(self):
        B = self.rng.normal(size=(3, 3))
        C = self.rng.normal(size=(3, 3))
        M = np.block([[np.zeros((3, 3)), B], [C, np.zeros((3, 3))]])
        # (-1)^(3*3) = -1
        self.assertAlmostEqual(float(np.linalg.det(M)), -float(np.linalg.det(B) * np.linalg.det(C)), places=11)

    def test_block_commuting_cd_identity(self):
        # When C and D commute, det([[A, B], [C, D]]) == det(AD - BC)
        A = np.array([[2.0, 1.0], [0.0, 3.0]])
        B = np.array([[1.0, 4.0], [-1.0, 2.0]])
        C = np.array([[1.0, 2.0], [0.0, 1.0]])
        D = np.array([[3.0, 5.0], [0.0, 3.0]])  # upper triangular Toeplitz commutes with C
        np.testing.assert_allclose(C @ D, D @ C, atol=1e-14)
        M = np.block([[A, B], [C, D]])
        self.assertAlmostEqual(float(np.linalg.det(M)), float(np.linalg.det(A @ D - B @ C)), places=12)

    def test_schur_haynsworth_inertia_spd(self):
        X = self.rng.normal(size=(5, 5))
        M = X.T @ X + 0.5 * np.eye(5)
        A, B, C, D = M[:2, :2], M[:2, 2:], M[2:, :2], M[2:, 2:]
        S = D - C @ np.linalg.solve(A, B)
        # Positive inertia counts add: 2 + 3 = 5 positive eigenvalues
        self.assertTrue(np.all(np.linalg.eigvalsh(A) > 0.0))
        self.assertTrue(np.all(np.linalg.eigvalsh(S) > 0.0))

    def test_kronecker_product_determinant_identity(self):
        A = self.rng.normal(size=(2, 2))
        B = self.rng.normal(size=(3, 3))
        det_kron = float(np.linalg.det(np.kron(A, B)))
        expected = float((np.linalg.det(A) ** 3) * (np.linalg.det(B) ** 2))
        self.assertAlmostEqual(det_kron, expected, places=10)

    def test_companion_matrix_constant_term_determinant(self):
        # Monic polynomial p(x) = x^3 + c2 x^2 + c1 x + c0 -> det(C) = (-1)^3 c0 = -c0
        c0, c1, c2 = 5.0, -2.0, 3.0
        C = np.array([
            [0.0, 0.0, -c0],
            [1.0, 0.0, -c1],
            [0.0, 1.0, -c2],
        ])
        self.assertAlmostEqual(float(np.linalg.det(C)), -c0, places=13)


# =============================================================================
# TIER 4: IEEE-754 OVERFLOW/UNDERFLOW, SLOGDET, MVN & DAGMA (15 TESTS)
# =============================================================================

class TestTier4IEEE754SlogdetAndML(unittest.TestCase):
    """Tier 4: Numerical float64 overflow/underflow vs slogdet, MVN & DAGMA."""

    def test_ieee_float64_det_finite_at_1023(self):
        val = float(np.linalg.det(2.0 * np.eye(1023)))
        self.assertTrue(math.isfinite(val))
        self.assertAlmostEqual(math.log2(val), 1023.0, places=9)

    def test_ieee_float64_det_overflows_at_1024(self):
        # Exact IEEE-754 2^1024 overflows float64; NumPy exp(slogdet) overflows by d=1025
        with np.errstate(over="ignore"):
            self.assertTrue(math.isinf(float(np.float64(2.0) ** 1024)))
            val_1025 = float(np.linalg.det(2.0 * np.eye(1025)))
        self.assertTrue(math.isinf(val_1025) and val_1025 > 0.0)

    def test_ieee_float64_det_overflows_at_1100(self):
        val = float(np.linalg.det(2.0 * np.eye(1100)))
        self.assertTrue(math.isinf(val))

    def test_ieee_float64_det_subnormal_nonzero_at_1074(self):
        val = float(np.linalg.det(0.5 * np.eye(1074)))
        self.assertGreater(val, 0.0)
        self.assertLess(val, 1e-320)

    def test_ieee_float64_det_underflows_to_zero_at_1075(self):
        # Exact IEEE-754 2^-1075 underflows to 0.0; NumPy exp(slogdet) hits 0.0 by d=1076
        self.assertEqual(float(np.float64(0.5) ** 1075), 0.0)
        val_1076 = float(np.linalg.det(0.5 * np.eye(1076)))
        self.assertEqual(val_1076, 0.0)

    def test_slogdet_exact_across_overflow_dimensions(self):
        for d in (1, 100, 1024, 1100, 1200, 2000):
            sign, logdet = np.linalg.slogdet(2.0 * np.eye(d))
            self.assertEqual(float(sign), 1.0)
            self.assertAlmostEqual(float(logdet), d * math.log(2.0), places=9)

    def test_slogdet_exact_across_underflow_dimensions(self):
        for d in (1, 100, 1075, 1100, 1200, 2000):
            sign, logdet = np.linalg.slogdet(0.5 * np.eye(d))
            self.assertEqual(float(sign), 1.0)
            self.assertAlmostEqual(float(logdet), -d * math.log(2.0), places=9)

    def test_slogdet_negative_determinant_sign_parity(self):
        A = np.diag([-2.0, 2.0, 2.0])
        sign, logdet = np.linalg.slogdet(A)
        self.assertEqual(float(sign), -1.0)
        self.assertAlmostEqual(float(logdet), 3.0 * math.log(2.0), places=13)

    def test_slogdet_singular_matrix_returns_zero_sign_and_neginf(self):
        A = np.array([[1.0, 2.0], [2.0, 4.0]])
        sign, logdet = np.linalg.slogdet(A)
        self.assertEqual(float(sign), 0.0)
        self.assertTrue(math.isinf(float(logdet)) and float(logdet) < 0.0)

    def test_slogdet_scale_and_product_identities(self):
        rng = np.random.default_rng(904)
        A = rng.normal(size=(8, 8)) + 3.0 * np.eye(8)
        B = rng.normal(size=(8, 8)) + 3.0 * np.eye(8)
        s_a, ld_a = np.linalg.slogdet(A)
        s_b, ld_b = np.linalg.slogdet(B)
        s_ab, ld_ab = np.linalg.slogdet(A @ B)
        self.assertEqual(float(s_a * s_b), float(s_ab))
        self.assertAlmostEqual(float(ld_a + ld_b), float(ld_ab), places=11)

    def test_mvn_log_likelihood_slogdet_vs_cholesky(self):
        rng = np.random.default_rng(905)
        d = 60
        X = rng.normal(size=(d, d))
        Sigma = (X.T @ X) / d + 0.5 * np.eye(d)
        L = np.linalg.cholesky(Sigma)
        logdet_chol = 2.0 * float(np.sum(np.log(np.diag(L))))
        sign, logdet_slog = np.linalg.slogdet(Sigma)
        self.assertEqual(float(sign), 1.0)
        self.assertAlmostEqual(logdet_chol, float(logdet_slog), places=10)

    def test_mvn_high_dim_1100_slogdet_avoids_det_underflow(self):
        d = 1100
        Sigma = 0.5 * np.eye(d)
        # Raw det underflows to 0.0 -> log(0) = -inf; slogdet stays finite
        self.assertEqual(float(np.linalg.det(Sigma)), 0.0)
        _, ld = np.linalg.slogdet(Sigma)
        neg_half_log_det = -0.5 * float(ld)
        self.assertAlmostEqual(neg_half_log_det, 0.5 * d * math.log(2.0), places=9)

    def test_dagma_acyclicity_zero_on_strictly_triangular_dag(self):
        d = 6
        W_dag = np.triu(np.array([
            [0.0, 0.8, -0.5, 0.2, 0.0, 0.4],
            [0.0, 0.0, 0.7, -0.3, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.9, -0.4, 0.2],
            [0.0, 0.0, 0.0, 0.0, 0.6, -0.1],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.8],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]), k=1)
        s = 2.0
        _, logdet = np.linalg.slogdet(s * np.eye(d) - W_dag * W_dag)
        h_dagma = -float(logdet) + d * math.log(s)
        self.assertAlmostEqual(h_dagma, 0.0, places=12)

    def test_dagma_acyclicity_strictly_positive_on_cycle(self):
        d = 4
        W_cycle = np.array([
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 0.5],
            [0.5, 0.0, 0.0, 0.0],
        ])
        s = 2.0
        sign, logdet = np.linalg.slogdet(s * np.eye(d) - W_cycle * W_cycle)
        self.assertEqual(float(sign), 1.0)
        h_dagma = -float(logdet) + d * math.log(s)
        self.assertGreater(h_dagma, 0.0)

    def test_dagma_high_dim_1100_dag_needs_slogdet(self):
        d = 1100
        s = 2.0
        # Superdiagonal DAG with s=2 -> s^d overflows det, but h_dagma == 0 via slogdet
        W = np.diag(np.full(d - 1, 0.4), k=1)
        M = s * np.eye(d) - W * W
        self.assertTrue(math.isinf(float(np.linalg.det(M))))
        _, logdet = np.linalg.slogdet(M)
        h_dagma = -float(logdet) + d * math.log(s)
        self.assertAlmostEqual(h_dagma, 0.0, places=9)


# =============================================================================
# TIER 5: STATIC AST & SCENE INTEGRITY TESTS (10 TESTS)
# =============================================================================

class TestTier5Sprint09ASTIntegrity(unittest.TestCase):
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
            "BaseDeterminantsLUBlocksScene",
            "Act1SignedAreaOrientation",
            "Act2VolumeLUParallelepiped",
            "Act3BlockSchurLemma",
            "Act4OverflowSlogdetDAGMA",
            "DeterminantsLUBlocksScene",
        }
        self.assertTrue(expected.issubset(classes), f"Missing classes: {expected - classes}")

    def test_base_scene_inherits_threedscene(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef) and node.name == "BaseDeterminantsLUBlocksScene":
                bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
                self.assertIn("ThreeDScene", bases)
                return
        self.fail("BaseDeterminantsLUBlocksScene not found")

    def test_fixed_in_frame_hud_registration_and_removal(self):
        attrs = {n.attr for n in ast.walk(self.tree) if isinstance(n, ast.Attribute)}
        self.assertIn("add_fixed_in_frame_mobjects", attrs)
        self.assertIn("remove_fixed_in_frame_mobjects", attrs)
        self.assertIn("move_camera", attrs)

    def test_hud_panel_and_right_angle_used(self):
        funcs = {n.name for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)}
        names = {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name)}
        self.assertIn("make_hud_panel", funcs)
        self.assertIn("RightAngle", names)
        self.assertIn("ValueTracker", names)
        self.assertIn("always_redraw", names)

    def test_set_color_by_tex_used_for_algebraic_morph(self):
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
            "A_SHEAR", "A_SCALE_SHEAR", "A_REFLECT",
            "L_3D", "U_3D", "A_3D", "A_3D_SINGULAR",
            "M_BLK", "SCHUR_BLK", "A_LEMMA", "MAX_DIM_IEEE",
        }
        self.assertTrue(required.issubset(assigned), f"Missing constants: {required - assigned}")

    def test_no_forbidden_eval_or_exec(self):
        forbidden = {"eval", "exec"}
        found = [
            n.func.id
            for n in ast.walk(self.tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in forbidden
        ]
        self.assertEqual(found, [])

    def test_dot3d_uses_lean_resolution_and_no_ambient_rotation_during_wait(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Dot3D":
                res_kw = [kw for kw in node.keywords if kw.arg == "resolution"]
                self.assertTrue(res_kw, "Dot3D must specify lean resolution=(6, 6)")
        self.assertNotIn("begin_ambient_camera_rotation", self.source)


if __name__ == "__main__":
    unittest.main()
