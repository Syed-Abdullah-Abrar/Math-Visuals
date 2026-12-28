#!/usr/bin/env python3
"""
Sprint 14 E2E Invariant Test Suite: Eckart-Young, Moore-Penrose Pseudo-Inverse & Conditioning
============================================================================================
References: MML §4.6, Murphy PML §7.5.3 & §7.5.5, VMLS §11.5, GATE DA PYQs

Covers (>=75 test items, 0 skipped):
- Eckart-Young spectral error ||A - A_k||_2 = sigma_{k+1} and Frobenius error ||A - A_k||_F < 1e-12
- Eckart-Young global optimality over random rank-k perturbations
- All 4 Moore-Penrose axioms (A A^+ A = A, A^+ A A^+ = A^+, symmetric projectors)
- Overdetermined min-residual & underdetermined min-norm optimality
- Condition number kappa_2(A) = sigma_max / sigma_min & perturbation bound
- Adversarial noise explosion (sigma1=10, sigma2=1e-4, ||db||=1e-3) vs pinv(rcond=1e-2)
- Static AST & curriculum integrity checks
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = REPO_ROOT / "linear_algebra" / "sprint_14_eckart_young_pinv" / "scene_eckart_young_pinv.py"
SPRINT_DIR = REPO_ROOT / "linear_algebra" / "sprint_14_eckart_young_pinv"


def truncated_svd(A: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    k = min(k, len(s))
    return (U[:, :k] * s[:k]) @ Vt[:k, :]


def build_test_matrix_16x16() -> np.ndarray:
    coords = np.linspace(-1.0, 1.0, 16)
    X, Y = np.meshgrid(coords, coords)
    return (
        2.5 * np.exp(-2.2 * (X**2 + Y**2))
        + 1.3 * np.outer(np.cos(math.pi * coords), np.sin(math.pi * coords))
        + 0.7 * np.outer(np.sin(2.0 * math.pi * coords), np.cos(2.0 * math.pi * coords))
        + 0.35 * np.cos(3.0 * X - 2.0 * Y)
        + 0.20 * np.exp(-6.0 * (X - 0.5 * Y) ** 2)
    )


A_16 = build_test_matrix_16x16()
S_16 = np.linalg.svd(A_16, compute_uv=False)


# -----------------------------------------------------------------------------
# 1. Eckart-Young-Mirsky Spectral & Frobenius Error Bounds (Parametrized)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("k", list(range(1, 16)))
def test_eckart_young_exact_spectral_error_equals_sigma_k_plus_1(k: int):
    Ak = truncated_svd(A_16, k)
    err2 = float(np.linalg.norm(A_16 - Ak, ord=2))
    assert abs(err2 - float(S_16[k])) < 1e-12


@pytest.mark.parametrize("k", list(range(1, 16)))
def test_eckart_young_exact_frobenius_error_equals_tail_rss(k: int):
    Ak = truncated_svd(A_16, k)
    err_f = float(np.linalg.norm(A_16 - Ak, ord="fro"))
    expected = float(np.sqrt(np.sum(S_16[k:] ** 2)))
    assert abs(err_f - expected) < 1e-12


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_eckart_young_beats_arbitrary_rank_k_matrices(k: int):
    Ak = truncated_svd(A_16, k)
    opt_2 = float(np.linalg.norm(A_16 - Ak, ord=2))
    opt_f = float(np.linalg.norm(A_16 - Ak, ord="fro"))
    rng = np.random.default_rng(1400 + k)
    for _ in range(10):
        B = rng.normal(size=(16, k)) @ rng.normal(size=(k, 16))
        assert opt_2 <= float(np.linalg.norm(A_16 - B, ord=2)) + 1e-12
        assert opt_f <= float(np.linalg.norm(A_16 - B, ord="fro")) + 1e-12


def test_rank1_outer_product_full_sum_reconstructs_a():
    U, s, Vt = np.linalg.svd(A_16, full_matrices=False)
    recon = sum(s[i] * np.outer(U[:, i], Vt[i, :]) for i in range(len(s)))
    assert float(np.linalg.norm(A_16 - recon, ord="fro")) < 1e-12


def test_lora_parameter_compression_ratio():
    m, n, k = 4096, 4096, 8
    dense_params = m * n
    lora_params = k * (m + n)
    assert lora_params < 0.005 * dense_params


# -----------------------------------------------------------------------------
# 2. Moore-Penrose Pseudo-Inverse 4 Axioms & Optimality (Parametrized)
# -----------------------------------------------------------------------------
PINV_CASES = [
    ("square_invertible", np.array([[2.0, -1.0], [0.5, 3.0]])),
    ("tall_full_col", np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])),
    ("wide_full_row", np.array([[1.2, 0.9, -0.5], [-0.4, 1.5, 2.0]])),
    ("rank1_2x2", np.array([[1.2, 0.9], [0.8, 0.6]])),
    ("rank2_4x3", np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0], [1.0, 3.0, 4.0], [-1.0, -1.0, -2.0]])),
    ("rank1_under_1x2", np.array([[1.2, 0.9]])),
    ("rank1_over_2x1", np.array([[1.5], [0.75]])),
    ("zero_3x2", np.zeros((3, 2), dtype=float)),
]


@pytest.mark.parametrize("name,A", PINV_CASES)
def test_moore_penrose_axiom_1_aba_equals_a(name: str, A: np.ndarray):
    Ap = np.linalg.pinv(A)
    np.testing.assert_allclose(A @ Ap @ A, A, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("name,A", PINV_CASES)
def test_moore_penrose_axiom_2_bab_equals_b(name: str, A: np.ndarray):
    Ap = np.linalg.pinv(A)
    np.testing.assert_allclose(Ap @ A @ Ap, Ap, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("name,A", PINV_CASES)
def test_moore_penrose_axiom_3_aa_pinv_symmetric(name: str, A: np.ndarray):
    Ap = np.linalg.pinv(A)
    P = A @ Ap
    np.testing.assert_allclose(P, P.T, atol=1e-12, err_msg=name)
    np.testing.assert_allclose(P @ P, P, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("name,A", PINV_CASES)
def test_moore_penrose_axiom_4_a_pinv_a_symmetric(name: str, A: np.ndarray):
    Ap = np.linalg.pinv(A)
    Q = Ap @ A
    np.testing.assert_allclose(Q, Q.T, atol=1e-12, err_msg=name)
    np.testing.assert_allclose(Q @ Q, Q, atol=1e-12, err_msg=name)


def test_pinv_matches_manual_svd_reciprocal():
    A = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0], [1.0, 3.0, 4.0], [-1.0, -1.0, -2.0]])
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s_inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > 1e-12)
    Ap_manual = (Vt.T * s_inv) @ U.T
    np.testing.assert_allclose(Ap_manual, np.linalg.pinv(A), atol=1e-12)


def test_overdetermined_min_residual_and_orthogonality():
    A = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]])
    b = np.array([2.1, 2.9, 5.2, 6.1])
    x_pinv = np.linalg.pinv(A) @ b
    r = b - A @ x_pinv
    np.testing.assert_allclose(A.T @ r, np.zeros(2), atol=1e-12)
    rng = np.random.default_rng(1410)
    for _ in range(20):
        x = x_pinv + rng.normal(size=2)
        assert np.linalg.norm(b - A @ x_pinv) <= np.linalg.norm(b - A @ x) + 1e-12


def test_underdetermined_min_norm_and_nullspace_orthogonality():
    A = np.array([[1.2, 0.9, -0.5], [-0.4, 1.5, 2.0]])
    b = np.array([2.25, 1.1])
    x_pinv = np.linalg.pinv(A) @ b
    np.testing.assert_allclose(A @ x_pinv, b, atol=1e-12)
    _, _, Vt = np.linalg.svd(A, full_matrices=True)
    n_vec = Vt[2, :]
    assert abs(float(np.dot(x_pinv, n_vec))) < 1e-12
    for alpha in [-2.0, -0.5, 0.5, 3.0]:
        x_alt = x_pinv + alpha * n_vec
        np.testing.assert_allclose(A @ x_alt, b, atol=1e-12)
        assert np.linalg.norm(x_pinv) < np.linalg.norm(x_alt)


# -----------------------------------------------------------------------------
# 3. Conditioning kappa_2(A) & Adversarial Noise vs rcond Recovery
# -----------------------------------------------------------------------------
def _rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


def test_condition_number_equals_sigma_max_over_sigma_min():
    A = _rot2d(0.45) @ np.diag([10.0, 1e-4]) @ _rot2d(-0.35).T
    s = np.linalg.svd(A, compute_uv=False)
    assert np.isclose(np.linalg.cond(A, 2), s[0] / s[-1], rtol=1e-10)
    assert np.isclose(np.linalg.cond(A, 2), 1e5, rtol=1e-6)


@pytest.mark.parametrize("sigma2", [1e-2, 1e-3, 1e-4, 1e-5])
def test_adversarial_noise_explosion_and_rcond_recovery(sigma2: float):
    U = _rot2d(0.45)
    V = _rot2d(-0.35)
    A = U @ np.diag([10.0, sigma2]) @ V.T
    x_true = V[:, 0]
    b_true = A @ x_true
    db = 1e-3 * U[:, 1]
    x_naive = np.linalg.solve(A, b_true + db)
    err_naive = float(np.linalg.norm(x_naive - x_true))
    assert np.isclose(err_naive, 1e-3 / sigma2, rtol=1e-6)
    x_reg = np.linalg.pinv(A, rcond=1e-2) @ (b_true + db)
    assert float(np.linalg.norm(x_reg - x_true)) < 1e-12


def test_perturbation_bound_holds_for_random_rhs():
    U = _rot2d(0.45)
    V = _rot2d(-0.35)
    A = U @ np.diag([10.0, 1e-2]) @ V.T
    kappa = float(np.linalg.cond(A, 2))
    rng = np.random.default_rng(1420)
    for _ in range(15):
        x = rng.normal(size=2)
        b = A @ x
        db = 1e-4 * rng.normal(size=2)
        dx = np.linalg.solve(A, b + db) - x
        lhs = float(np.linalg.norm(dx) / np.linalg.norm(x))
        rhs = kappa * float(np.linalg.norm(db) / np.linalg.norm(b))
        assert lhs <= rhs + 1e-12


def test_gate_full_rank_pinv_closed_forms_and_kappa_squared():
    A_tall = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(np.linalg.pinv(A_tall), np.linalg.inv(A_tall.T @ A_tall) @ A_tall.T, atol=1e-12)
    A_wide = A_tall.T
    np.testing.assert_allclose(np.linalg.pinv(A_wide), A_wide.T @ np.linalg.inv(A_wide @ A_wide.T), atol=1e-12)
    assert np.isclose(np.linalg.cond(A_tall.T @ A_tall), np.linalg.cond(A_tall) ** 2, rtol=1e-11)


# -----------------------------------------------------------------------------
# 4. Static AST & Curriculum Integrity Checks
# -----------------------------------------------------------------------------
def _parse_scene_ast() -> ast.AST:
    assert SCENE_PATH.exists(), f"Missing scene file: {SCENE_PATH}"
    return ast.parse(SCENE_PATH.read_text(encoding="utf-8"), filename=str(SCENE_PATH))


def test_required_sprint14_files_exist():
    for fname in ("brief.md", "storyboard.md", "scene_eckart_young_pinv.py", "tweaks_prompts.md", "README.md"):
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
    assert found == [], f"Deprecated symbols found: {found}"


def test_ast_scene_classes_and_modern_primitives():
    src = SCENE_PATH.read_text(encoding="utf-8")
    tree = _parse_scene_ast()
    classes = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    expected = {
        "BaseEckartYoungPinvScene",
        "Act1Rank1OuterProducts",
        "Act2EckartYoungAndLoRA",
        "Act3MoorePenrosePinv",
        "Act4ConditioningAndRcond",
        "EckartYoungPinvScene",
    }
    assert expected.issubset(classes), f"Missing classes: {expected - classes}"
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert "ValueTracker" in names
    assert "always_redraw" in names
    assert "RightAngle" in names
    assert "set_color_by_tex" in attrs or "set_color_by_tex_to_color_map" in attrs
    assert "0.22" in src
    assert "eval" not in names and "exec" not in names
