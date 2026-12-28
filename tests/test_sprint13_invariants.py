#!/usr/bin/env python3
"""
Sprint 13 E2E Invariant Test Suite: SVD Geometry & Polar Decomposition
=====================================================================
References: MML §4.5, Murphy PML §7.5.1-7.5.2 & §7.5.4, ILA Ch. 9, GATE DA PYQs

Covers (>=75 test items, 0 skipped):
- Reconstruction ||A - U Sigma V^T||_F < 1e-12 (square, tall, wide, rank-deficient, defective, zero)
- Orthonormality U^T U = I_m, V^T V = I_n & descending singular values sigma_1 >= sigma_2 >= ... >= 0
- Universal sphere-to-ellipsoid mapping A v_i = sigma_i u_i & A^T u_i = sigma_i v_i
- SVD-EVD Bridge: A^T A = V Sigma^2 V^T, A A^T = U Sigma^2 U^T, norms, determinants
- Four Fundamental Subspaces orthogonality & Rank-Nullity dimensions
- Polar Decomposition A = Q P (Q orthogonal, P symmetric PSD, Procrustes optimality)
- Static AST & ManimCE v0.18+ integrity checks
"""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_13_svd_geometry" / "scene_svd_geometry.py"
SPRINT_DIR = REPO_ROOT / "linear_algebra" / "sprint_13_svd_geometry"


def full_svd(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return full U, s, Sigma_full, Vt for any m x n matrix A."""
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    Sigma = np.zeros((m, n), dtype=float)
    np.fill_diagonal(Sigma, s)
    return U, s, Sigma, Vt


def polar_decompose(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Polar decomposition A = Q P via SVD (Q orthogonal, P symmetric PSD)."""
    U, s, Vt = np.linalg.svd(A, full_matrices=True)
    Q = U @ Vt
    P = Vt.T @ np.diag(s) @ Vt
    return Q, P


# -----------------------------------------------------------------------------
# 1. Reconstruction, Orthonormality & Singular Value Ordering (Parametrized)
# -----------------------------------------------------------------------------
MATRIX_CASES = [
    ("square_2x2", np.array([[1.5, 0.9], [0.1, 0.8]])),
    ("defective_shear", np.array([[1.4, 1.3], [0.0, 1.4]])),
    ("square_3x3", np.array([[2.0, -1.0, 0.5], [0.3, 1.7, -0.8], [-1.2, 0.4, 2.1]])),
    ("tall_4x2", np.array([[1.0, 2.0], [-0.5, 1.5], [2.2, -0.7], [0.3, 0.9]])),
    ("tall_5x3", np.array([[1.0, 0.0, -1.0], [2.0, 1.0, 0.5], [-1.0, 3.0, 2.0], [0.5, -1.5, 1.0], [1.2, 0.4, -0.8]])),
    ("wide_2x3", np.array([[1.3, 0.5, -0.4], [0.2, 1.1, 0.6]])),
    ("wide_2x4", np.array([[3.0, -1.0, 2.0, 0.5], [1.0, 4.0, -0.5, 1.5]])),
    ("rank1_2x2", np.array([[1.2, 0.9], [0.8, 0.6]])),
    ("rank1_3x3", np.outer([1.0, -2.0, 3.0], [0.5, 1.5, -1.0])),
    ("rank2_4x4", np.array([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 1.5, -2.0], [1.5, 1.0, 4.5, 2.0], [0.0, 3.0, 0.0, 6.0]])),
    ("diagonal_sign_flip", np.diag([-3.0, 0.5, -0.1, 2.0])),
    ("zero_3x4", np.zeros((3, 4), dtype=float)),
]


@pytest.mark.parametrize("name,A", MATRIX_CASES)
def test_svd_reconstruction_error_below_1e12(name: str, A: np.ndarray):
    U, _, Sigma, Vt = full_svd(A)
    recon = U @ Sigma @ Vt
    err = float(np.linalg.norm(A - recon, ord="fro"))
    assert err < 1e-12, f"{name}: ||A - U Sigma V^T||_F = {err}"


@pytest.mark.parametrize("name,A", MATRIX_CASES)
def test_svd_u_and_v_orthonormality(name: str, A: np.ndarray):
    m, n = A.shape
    U, _, _, Vt = full_svd(A)
    np.testing.assert_allclose(U.T @ U, np.eye(m), atol=1e-12, err_msg=name)
    np.testing.assert_allclose(U @ U.T, np.eye(m), atol=1e-12, err_msg=name)
    np.testing.assert_allclose(Vt.T @ Vt, np.eye(n), atol=1e-12, err_msg=name)
    np.testing.assert_allclose(Vt @ Vt.T, np.eye(n), atol=1e-12, err_msg=name)


@pytest.mark.parametrize("name,A", MATRIX_CASES)
def test_singular_values_nonnegative_and_descending(name: str, A: np.ndarray):
    _, s, _, _ = full_svd(A)
    assert np.all(s >= -1e-15), f"{name}: negative singular values {s}"
    assert np.all(np.diff(s) <= 1e-13), f"{name}: singular values not descending {s}"


@pytest.mark.parametrize("name,A", MATRIX_CASES)
def test_singular_pair_mapping_avi_equals_sigma_ui(name: str, A: np.ndarray):
    U, s, _, Vt = full_svd(A)
    for i, sigma in enumerate(s):
        v_i = Vt[i, :]
        u_i = U[:, i]
        np.testing.assert_allclose(A @ v_i, sigma * u_i, atol=1e-12)
        np.testing.assert_allclose(A.T @ u_i, sigma * v_i, atol=1e-12)


# -----------------------------------------------------------------------------
# 2. SVD-EVD Bridge, Norms, Rank & Determinant Invariants
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("name,A", MATRIX_CASES)
def test_svd_evd_bridge_gram_matrices(name: str, A: np.ndarray):
    U, _, Sigma, Vt = full_svd(A)
    V = Vt.T
    np.testing.assert_allclose(A.T @ A, V @ (Sigma.T @ Sigma) @ V.T, atol=1e-11)
    np.testing.assert_allclose(A @ A.T, U @ (Sigma @ Sigma.T) @ U.T, atol=1e-11)


@pytest.mark.parametrize("name,A", MATRIX_CASES)
def test_gram_shared_nonzero_eigenvalues_equal_sigma_sq(name: str, A: np.ndarray):
    _, s, _, _ = full_svd(A)
    eig_ata = np.sort(np.maximum(np.linalg.eigvalsh(A.T @ A), 0.0))[::-1]
    eig_aat = np.sort(np.maximum(np.linalg.eigvalsh(A @ A.T), 0.0))[::-1]
    k = len(s)
    np.testing.assert_allclose(eig_ata[:k], s**2, atol=1e-11)
    np.testing.assert_allclose(eig_aat[:k], s**2, atol=1e-11)
    if A.shape[1] > k:
        np.testing.assert_allclose(eig_ata[k:], 0.0, atol=1e-11)
    if A.shape[0] > k:
        np.testing.assert_allclose(eig_aat[k:], 0.0, atol=1e-11)


@pytest.mark.parametrize("name,A", MATRIX_CASES)
def test_spectral_and_frobenius_norm_identities(name: str, A: np.ndarray):
    _, s, _, _ = full_svd(A)
    assert np.isclose(np.linalg.norm(A, ord=2), s[0], atol=1e-12)
    assert np.isclose(np.linalg.norm(A, ord="fro"), float(np.sqrt(np.sum(s**2))), atol=1e-12)
    assert np.isclose(np.trace(A.T @ A), float(np.sum(s**2)), atol=1e-12)


# -----------------------------------------------------------------------------
# 3. Four Fundamental Subspaces & Orthogonality
# -----------------------------------------------------------------------------
SUBSPACE_CASES = [
    ("rank1_2x2", np.array([[1.2, 0.9], [0.8, 0.6]])),
    ("wide_2x3", np.array([[1.3, 0.5, -0.4], [0.2, 1.1, 0.6]])),
    ("rank2_4x4", np.array([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 1.5, -2.0], [1.5, 1.0, 4.5, 2.0], [0.0, 3.0, 0.0, 6.0]])),
    ("tall_rank1_4x3", np.outer([1.0, -2.0, 0.5, 3.0], [2.0, -1.0, 1.5])),
]


@pytest.mark.parametrize("name,A", SUBSPACE_CASES)
def test_four_fundamental_subspaces_orthogonality_and_nullspace(name: str, A: np.ndarray):
    m, n = A.shape
    U, s, _, Vt = full_svd(A)
    tol = 1e-11
    r = int(np.sum(s > tol))
    C_AT = Vt[:r, :].T      # n x r
    N_A = Vt[r:, :].T       # n x (n - r)
    C_A = U[:, :r]          # m x r
    N_AT = U[:, r:]         # m x (m - r)

    assert C_AT.shape[1] + N_A.shape[1] == n
    assert C_A.shape[1] + N_AT.shape[1] == m

    if C_AT.shape[1] > 0 and N_A.shape[1] > 0:
        np.testing.assert_allclose(C_AT.T @ N_A, np.zeros((r, n - r)), atol=1e-12)
    if C_A.shape[1] > 0 and N_AT.shape[1] > 0:
        np.testing.assert_allclose(C_A.T @ N_AT, np.zeros((r, m - r)), atol=1e-12)
    if N_A.shape[1] > 0:
        np.testing.assert_allclose(A @ N_A, np.zeros((m, n - r)), atol=1e-12)
    if N_AT.shape[1] > 0:
        np.testing.assert_allclose(A.T @ N_AT, np.zeros((n, m - r)), atol=1e-12)


# -----------------------------------------------------------------------------
# 4. Polar Decomposition, Sphere-to-Ellipsoid, Defective EVD & GATE/ML Bridges
# -----------------------------------------------------------------------------
POLAR_CASES = [
    ("generic_2x2", np.array([[1.4, -0.8], [0.6, 1.0]])),
    ("defective_2x2", np.array([[1.4, 1.3], [0.0, 1.4]])),
    ("reflection_det_neg", np.array([[1.2, 2.5], [0.8, -0.4]])),
    ("generic_3x3", np.array([[2.0, -1.0, 0.5], [0.3, 1.7, -0.8], [-1.2, 0.4, 2.1]])),
    ("singular_3x3", np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [-1.0, 0.5, 1.0]])),
]


@pytest.mark.parametrize("name,A", POLAR_CASES)
def test_polar_decomposition_invariants(name: str, A: np.ndarray):
    n = A.shape[0]
    Q, P = polar_decompose(A)
    np.testing.assert_allclose(Q @ P, A, atol=1e-12)
    np.testing.assert_allclose(Q.T @ Q, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    eigs_p = np.linalg.eigvalsh(P)
    assert np.all(eigs_p >= -1e-12), f"{name}: P not PSD: {eigs_p}"


def test_polar_q_is_nearest_orthogonal_procrustes():
    A = np.array([[1.4, -0.8], [0.6, 1.0]])
    Q, _ = polar_decompose(A)
    best_dist = float(np.linalg.norm(A - Q, ord="fro"))
    rng = np.random.default_rng(1301)
    for _ in range(50):
        R, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        assert best_dist <= float(np.linalg.norm(A - R, ord="fro")) + 1e-12


def test_defective_matrix_evd_failure_vs_svd_success():
    A_def = np.array([[1.4, 1.3], [0.0, 1.4]])
    vals, vecs = np.linalg.eig(A_def)
    np.testing.assert_allclose(vals, [1.4, 1.4], atol=1e-12)
    # Eigenvectors are collinear (rank 1), cannot invert eigenvector matrix accurately
    assert abs(np.linalg.det(vecs)) < 1e-7
    U, s, Vt = np.linalg.svd(A_def)
    np.testing.assert_allclose(U @ np.diag(s) @ Vt, A_def, atol=1e-13)
    assert abs(float(np.dot(A_def @ Vt[0], A_def @ Vt[1]))) < 1e-13


def test_determinant_magnitude_equals_product_of_singular_values():
    rng = np.random.default_rng(1302)
    for _ in range(5):
        A = rng.normal(size=(4, 4))
        s = np.linalg.svd(A, compute_uv=False)
        assert np.isclose(abs(np.linalg.det(A)), float(np.prod(s)), atol=1e-11)


def test_unitary_invariance_of_spectral_and_frobenius_norms():
    rng = np.random.default_rng(1303)
    A = rng.normal(size=(4, 3))
    Q1, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    Q2, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    B = Q1 @ A @ Q2
    assert np.isclose(np.linalg.norm(B, 2), np.linalg.norm(A, 2), atol=1e-12)
    assert np.isclose(np.linalg.norm(B, "fro"), np.linalg.norm(A, "fro"), atol=1e-12)


def test_gate_rank1_outer_product_shortcut():
    a = np.array([3.0, -4.0, 12.0])
    b = np.array([1.0, 2.0, -2.0])
    A = np.outer(a, b)
    s = np.linalg.svd(A, compute_uv=False)
    expected_s1 = float(np.linalg.norm(a) * np.linalg.norm(b))
    assert np.isclose(s[0], expected_s1, atol=1e-12)
    np.testing.assert_allclose(s[1:], 0.0, atol=1e-12)


def test_ml_pca_covariance_via_svd_without_squaring_condition():
    rng = np.random.default_rng(1304)
    X = rng.normal(size=(60, 4))
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    C = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigvals = np.linalg.eigvalsh(C)[::-1]
    np.testing.assert_allclose(eigvals, (s**2) / (Xc.shape[0] - 1), atol=1e-12)
    np.testing.assert_allclose(C @ Vt.T, Vt.T @ np.diag((s**2) / (Xc.shape[0] - 1)), atol=1e-12)


# -----------------------------------------------------------------------------
# 5. Static AST & Curriculum Integrity Checks
# -----------------------------------------------------------------------------
def _parse_scene_ast() -> ast.AST:
    assert SCENE_PATH.exists(), f"Missing scene file: {SCENE_PATH}"
    return ast.parse(SCENE_PATH.read_text(encoding="utf-8"), filename=str(SCENE_PATH))


def test_required_sprint13_files_exist():
    for fname in ("brief.md", "storyboard.md", "scene_svd_geometry.py", "tweaks_prompts.md", "README.md"):
        assert (SPRINT_DIR / fname).exists(), f"Missing {fname}"


def test_brief_has_mandatory_six_sections():
    text = (SPRINT_DIR / "brief.md").read_text(encoding="utf-8")
    for heading in (
        "## 1. Geometric Action",
        "## 2. Geometric Invariant",
        "## 3. Algebraic-to-Visual Dictionary",
        "## 4. Textbook Reference Map",
        "## 5. Frontier ML Bridge",
        "## 6. GATE CS/DA 10-Second Invariant Shortcuts",
    ):
        assert heading in text, f"Missing brief section: {heading}"


def test_ast_no_deprecated_manimlib_symbols():
    tree = _parse_scene_ast()
    deprecated = {"CONFIG", "ShowCreation", "TexMobject", "TextMobject", "ApplyMethod"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in deprecated:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in deprecated:
            found.append(node.attr)
    assert found == [], f"Deprecated manimlib symbols found: {found}"


def test_ast_scene_classes_and_threedscene_inheritance():
    tree = _parse_scene_ast()
    classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    expected = {
        "BaseSVDGeometryScene",
        "Act1UniversalSphereToEllipsoid",
        "Act2ChoreographedWarp",
        "Act3SVDEVDBridgeAndSubspaces",
        "Act4Collapse3DAndPolar",
        "SVDGeometryScene",
    }
    assert expected.issubset(classes.keys()), f"Missing classes: {expected - set(classes.keys())}"
    base_cls = classes["BaseSVDGeometryScene"]
    base_names = [b.id for b in base_cls.bases if isinstance(b, ast.Name)]
    assert "ThreeDScene" in base_names


def test_ast_hud_fixed_in_frame_and_modern_primitives():
    src = SCENE_PATH.read_text(encoding="utf-8")
    tree = _parse_scene_ast()
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "ValueTracker" in names
    assert "always_redraw" in names
    assert "RightAngle" in names
    assert "add_fixed_in_frame_mobjects" in attrs
    assert "remove_fixed_in_frame_mobjects" in attrs
    assert "set_color_by_tex" in attrs or "set_color_by_tex_to_color_map" in attrs
    assert "0.22" in src
    assert "eval" not in names and "exec" not in names
