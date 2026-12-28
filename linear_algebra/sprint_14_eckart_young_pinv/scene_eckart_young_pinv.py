"""
Sprint 14: Eckart-Young Low-Rank Approximation, Moore-Penrose Pseudo-Inverse & Conditioning (ManimCE v0.18+)
Curriculum: Linear Algebra & Theoretical CS / Machine Learning Foundations
References: MML §4.6, Murphy PML §7.5.3 & §7.5.5, VMLS §11.5, GATE DA PYQs

This production script implements the 4-act pedagogical narrative:
- Act 1: Rank-1 Outer Product Sum (16x16 matrix heatmap assembled layer-by-layer + live scree plot)
- Act 2: Eckart-Young Optimality & LoRA Compression (||A-A_k||_2 = sigma_{k+1}, ||A-A_k||_F, k(m+n) << mn)
- Act 3: Moore-Penrose Pseudo-Inverse (A^+ = V Sigma^+ U^T, min-residual & min-norm optimality)
- Act 4: Conditioning kappa(A) = sigma_max / sigma_min & Truncated SVD rcond Noise Recovery

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py EckartYoungPinvScene
    Single Act Test:   manim -ql linear_algebra/sprint_14_eckart_young_pinv/scene_eckart_young_pinv.py Act1Rank1OuterProducts
"""

from __future__ import annotations

import math
import numpy as np
from manim import *

# -----------------------------------------------------------------------------
# Semantic Color Palette
# -----------------------------------------------------------------------------
I_HAT_COLOR = "#83C167"       # Green   - Target / stable rcond recovery / C(A^T)
J_HAT_COLOR = "#FC6255"       # Red     - Residual / negative heatmap / explosion
K_HAT_COLOR = "#58C4DD"       # Cyan    - Rank-1 layer / C(A) / A^+
VEC_COLOR = "#FFFF00"         # Yellow  - Scree highlight / b / x^+
SUBSPACE_COLOR = "#29ABCA"    # Teal    - RightAngle markers / LoRA badge
ERROR_COLOR = "#FF862F"       # Orange  - Spectral error sigma_{k+1} / kappa noise
AREA_COLOR = "#9A72AC"        # Purple  - Frobenius error / affine manifold
GHOST_COLOR = "#414868"       # Slate   - Dimmed ghost reference grids (0.22)
ORIGIN_COLOR = "#FFFFFF"      # White   - Origin anchor
BG_COLOR = "#1C1C24"          # Dark Slate background
PANEL_BORDER = "#414868"      # Slate outline
TEXT_COLOR = "#ECEFF4"        # High-contrast off-white
MUTED_TEXT = "#A9B1D6"        # Muted subtitle text


# -----------------------------------------------------------------------------
# Dynamic NumPy Constants & Pre-Flight Verification (Zero Hardcoded Decimals)
# -----------------------------------------------------------------------------
GRID_N = 16
MAX_RANK_SHOW = 8


def build_structured_matrix(n: int = GRID_N) -> np.ndarray:
    """Build a structured 16x16 matrix with rich decaying singular spectrum."""
    coords = np.linspace(-1.0, 1.0, n)
    X, Y = np.meshgrid(coords, coords)
    return (
        2.5 * np.exp(-2.2 * (X**2 + Y**2))
        + 1.3 * np.outer(np.cos(math.pi * coords), np.sin(math.pi * coords))
        + 0.7 * np.outer(np.sin(2.0 * math.pi * coords), np.cos(2.0 * math.pi * coords))
        + 0.35 * np.cos(3.0 * X - 2.0 * Y)
        + 0.20 * np.exp(-6.0 * (X - 0.5 * Y) ** 2)
    )


A_IMG = build_structured_matrix(GRID_N)
U_IMG, S_IMG, VT_IMG = np.linalg.svd(A_IMG, full_matrices=True)
IMG_VMIN = float(np.min(A_IMG))
IMG_VMAX = float(np.max(A_IMG))
TOTAL_ENERGY = float(np.sum(S_IMG**2))

# Act 3: Overdetermined (m=2, n=1) & Underdetermined (m=1, n=2) clean systems
A_OVER_VEC = np.array([1.5, 0.75], dtype=float)
B_OVER = np.array([1.0, 2.0], dtype=float)
A_OVER_MAT = A_OVER_VEC.reshape(2, 1)
X_OVER_PINV = float((np.linalg.pinv(A_OVER_MAT) @ B_OVER)[0])
B_PROJ_OVER = A_OVER_VEC * X_OVER_PINV

A_UNDER_ROW = np.array([1.2, 0.9], dtype=float)
A_UNDER_MAT = A_UNDER_ROW.reshape(1, 2)
B_UNDER = np.array([2.25], dtype=float)
X_UNDER_PINV = np.linalg.pinv(A_UNDER_MAT) @ B_UNDER
N_UNDER_DIR = np.array([-0.6, 0.8], dtype=float)  # unit vector in N(A_UNDER_MAT)

# Act 4: Ill-conditioned matrix (sigma1=10, sigma2=1e-4 -> kappa=1e5) & rcond=1e-2
def rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


SIGMA_ILL = np.array([10.0, 1e-4], dtype=float)
NOISE_EPS = 1e-3
RCOND_THRESH = 1e-2
U_ILL = rot2d(0.45)
V_ILL = rot2d(-0.35)
A_ILL = U_ILL @ np.diag(SIGMA_ILL) @ V_ILL.T
X_TRUE_ILL = V_ILL[:, 0]
B_TRUE_ILL = A_ILL @ X_TRUE_ILL
DELTA_B_ILL = NOISE_EPS * U_ILL[:, 1]
X_NAIVE_ILL = np.linalg.solve(A_ILL, B_TRUE_ILL + DELTA_B_ILL)
X_RCOND_ILL = np.linalg.pinv(A_ILL, rcond=RCOND_THRESH) @ (B_TRUE_ILL + DELTA_B_ILL)

# Pre-flight verification
assert np.allclose(U_IMG @ np.diag(S_IMG) @ VT_IMG, A_IMG, atol=1e-12)
assert abs(float(np.dot(B_OVER - B_PROJ_OVER, A_OVER_VEC))) < 1e-13
assert np.isclose(float((A_UNDER_MAT @ X_UNDER_PINV)[0]), float(B_UNDER[0]), atol=1e-13)
assert abs(float(np.dot(X_UNDER_PINV, N_UNDER_DIR))) < 1e-13
assert np.isclose(np.linalg.cond(A_ILL), 1e5, rtol=1e-6)
assert np.isclose(float(np.linalg.norm(X_NAIVE_ILL - X_TRUE_ILL)), 10.0, atol=1e-6)
assert float(np.linalg.norm(X_RCOND_ILL - X_TRUE_ILL)) < 1e-12


# -----------------------------------------------------------------------------
# Visual & Geometry Helpers
# -----------------------------------------------------------------------------
def make_hud_panel(
    content: Mobject,
    padding: float = 0.16,
    fill_color=BLACK,
    fill_opacity: float = 0.88,
    stroke_color: str = PANEL_BORDER,
    stroke_width: float = 1.5,
    corner_radius: float = 0.1,
    min_width: float = 0.0,
) -> VGroup:
    """Wrap HUD text/math in a dark rounded panel with z_index=10."""
    w = max(content.width + 2.0 * padding, min_width)
    h = content.height + 2.0 * padding
    bg = RoundedRectangle(
        corner_radius=corner_radius,
        width=w,
        height=h,
        fill_color=fill_color,
        fill_opacity=fill_opacity,
        stroke_color=stroke_color,
        stroke_width=stroke_width,
    )
    bg.move_to(content.get_center())
    panel = VGroup(bg, content)
    panel.set_z_index(10)
    content.set_z_index(11)
    return panel


def value_to_hex_color(val: float, vmin: float, vmax: float) -> str:
    """Map scalar matrix entry cleanly onto diverging red-slate-cyan/yellow palette."""
    span = max(vmax - vmin, 1e-9)
    mid = 0.5 * (vmin + vmax)
    norm = max(-1.0, min(1.0, 2.0 * (val - mid) / span))
    if norm >= 0.0:
        return interpolate_color(ManimColor("#222638"), ManimColor(K_HAT_COLOR), norm).to_hex()
    return interpolate_color(ManimColor("#222638"), ManimColor(J_HAT_COLOR), -norm).to_hex()


def make_heatmap_grid(
    mat: np.ndarray,
    cell_size: float = 0.18,
    vmin: float = IMG_VMIN,
    vmax: float = IMG_VMAX,
    border_color: str = PANEL_BORDER,
) -> VGroup:
    """Build an n x n colored square heatmap grid with outer frame."""
    rows, cols = mat.shape
    squares = VGroup()
    for r in range(rows):
        for c in range(cols):
            sq = Square(
                side_length=cell_size,
                fill_color=value_to_hex_color(float(mat[r, c]), vmin, vmax),
                fill_opacity=1.0,
                stroke_width=0.25,
                stroke_color="#16161E",
            )
            sq.move_to(np.array([(c - (cols - 1) / 2.0) * cell_size, ((rows - 1) / 2.0 - r) * cell_size, 0.0]))
            squares.add(sq)
    frame = SurroundingRectangle(squares, buff=0.04, color=border_color, stroke_width=1.8)
    return VGroup(squares, frame)


def update_heatmap_colors(grid: VGroup, mat: np.ndarray, vmin: float, vmax: float):
    """Mutate fill colors of existing 16x16 heatmap squares in-place (zero rebuild overhead)."""
    squares = grid[0]
    rows, cols = mat.shape
    idx = 0
    for r in range(rows):
        for c in range(cols):
            squares[idx].set_fill(value_to_hex_color(float(mat[r, c]), vmin, vmax), opacity=1.0)
            idx += 1


def rank_k_approx(k: int) -> np.ndarray:
    """Compute exact rank-k SVD truncation A_k."""
    if k <= 0:
        return np.zeros_like(A_IMG)
    return (U_IMG[:, :k] * S_IMG[:k]) @ VT_IMG[:k, :]


def rank_k_layer(k_idx: int) -> np.ndarray:
    """Compute 0-indexed rank-1 layer sigma_i u_i v_i^T."""
    return S_IMG[k_idx] * np.outer(U_IMG[:, k_idx], VT_IMG[k_idx, :])


def build_ghost_plane(
    x_lim: float,
    y_lim: float,
    scale: float,
    center: np.ndarray,
) -> tuple[NumberPlane, NumberPlane]:
    """Create dimmed ghost reference grid (stroke_opacity=0.22) behind foreground NumberPlane."""
    x_len = 2.0 * x_lim * scale
    y_len = 2.0 * y_lim * scale
    ghost = NumberPlane(
        x_range=[-x_lim, x_lim, 1],
        y_range=[-y_lim, y_lim, 1],
        x_length=x_len,
        y_length=y_len,
        background_line_style={"stroke_color": GHOST_COLOR, "stroke_width": 1.2, "stroke_opacity": 0.22},
        axis_config={"stroke_color": GHOST_COLOR, "stroke_width": 1.5, "stroke_opacity": 0.22, "include_ticks": False},
    ).move_to(center)
    fg = NumberPlane(
        x_range=[-x_lim, x_lim, 1],
        y_range=[-y_lim, y_lim, 1],
        x_length=x_len,
        y_length=y_len,
        background_line_style={"stroke_color": "#4C566A", "stroke_width": 1.1, "stroke_opacity": 0.45},
        axis_config={"stroke_color": "#8892B0", "stroke_width": 1.6, "include_ticks": False},
    ).move_to(center)
    return ghost, fg


def safe_arrow_2d(origin: np.ndarray, vec2: np.ndarray, scale: float, color: str, stroke_width: float = 4.0) -> VMobject:
    end = origin + np.array([float(vec2[0]) * scale, float(vec2[1]) * scale, 0.0])
    if float(np.linalg.norm(end - origin)) < 0.03:
        return Dot(origin, radius=0.05, color=color)
    return Arrow(origin, end, buff=0.0, color=color, stroke_width=stroke_width, max_tip_length_to_length_ratio=0.18)


def safe_right_angle(p_origin: np.ndarray, p1: np.ndarray, p2: np.ndarray, length: float = 0.20, color: str = SUBSPACE_COLOR) -> VMobject:
    d1 = p1[:2] - p_origin[:2]
    d2 = p2[:2] - p_origin[:2]
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-4 or n2 < 1e-4:
        return VMobject()
    u1, u2 = d1 / n1, d2 / n2
    if abs(float(np.dot(u1, u2))) > 2e-2:
        return VMobject()
    l1 = Line(p_origin, p_origin + np.array([u1[0], u1[1], 0.0]))
    l2 = Line(p_origin, p_origin + np.array([u2[0], u2[1], 0.0]))
    return RightAngle(l1, l2, length=length, quadrant=(1, 1), color=color, stroke_width=2.2)


# -----------------------------------------------------------------------------
# Base Scene Class
# -----------------------------------------------------------------------------
class BaseEckartYoungPinvScene(Scene):
    """Master base class for Sprint 14 providing HUD pinning and all 4 acts."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR

    def pin_hud(self, panel: Mobject, corner=UL, buff: float = 0.2) -> Mobject:
        panel.to_corner(corner, buff=buff)
        return panel

    # -------------------------------------------------------------------------
    # Act 1: Rank-1 Outer Product Sum (16x16 Heatmap + Live Scree Plot)
    # -------------------------------------------------------------------------
    def run_act1(self, is_standalone: bool = True):
        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Sprint 14: Eckart-Young, Pseudo-Inverse & Conditioning", font_size=19, color=TEXT_COLOR, weight=BOLD),
                    Text("Act 1: Rank-1 Outer Product Matrix Assembly (16x16)", font_size=13, color=SUBSPACE_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
            buff=0.2,
        )
        ur_panel = self.pin_hud(
            make_hud_panel(
                MathTex(r"A_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top", font_size=20, color=TEXT_COLOR),
            ),
            corner=UR,
            buff=0.2,
        )

        layer_grid = make_heatmap_grid(rank_k_layer(0), cell_size=0.175, vmin=-2.0, vmax=2.0, border_color=K_HAT_COLOR).move_to(LEFT * 4.2 + DOWN * 0.05)
        cum_grid = make_heatmap_grid(rank_k_approx(1), cell_size=0.175, vmin=IMG_VMIN, vmax=IMG_VMAX, border_color=I_HAT_COLOR).move_to(LEFT * 0.65 + DOWN * 0.05)
        target_ref = make_heatmap_grid(A_IMG, cell_size=0.082, vmin=IMG_VMIN, vmax=IMG_VMAX, border_color=VEC_COLOR).move_to(RIGHT * 4.95 + UP * 1.70)

        lbl_layer = make_hud_panel(MathTex(r"\sigma_k \mathbf{u}_k \mathbf{v}_k^\top", font_size=17, color=K_HAT_COLOR), padding=0.09, stroke_color=K_HAT_COLOR).next_to(layer_grid, UP, buff=0.14)
        lbl_cum = make_hud_panel(MathTex(r"A_k \text{ (Cumulative)}", font_size=16, color=I_HAT_COLOR), padding=0.09, stroke_color=I_HAT_COLOR).next_to(cum_grid, UP, buff=0.14)
        lbl_ref = Text("Target A", font_size=13, color=VEC_COLOR, weight=BOLD).next_to(target_ref, UP, buff=0.06)

        # Scree Plot on Right
        scree_axes = Axes(
            x_range=[0.5, 16.5, 2],
            y_range=[0, 20, 5],
            x_length=4.5,
            y_length=2.1,
            axis_config={"color": "#8892B0", "stroke_width": 1.5, "include_tip": False},
        ).move_to(RIGHT * 3.45 + DOWN * 0.85)
        scree_title = Text("Singular Value Scree Plot", font_size=13, color=MUTED_TEXT).next_to(scree_axes, UP, buff=0.10)

        bars = VGroup()
        for i in range(GRID_N):
            val = float(S_IMG[i])
            p_bot = scree_axes.c2p(i + 1, 0.0)
            p_top = scree_axes.c2p(i + 1, val)
            h_bar = max(p_top[1] - p_bot[1], 0.02)
            bar = Rectangle(
                width=0.18,
                height=h_bar,
                fill_color=GHOST_COLOR,
                fill_opacity=0.65,
                stroke_color=PANEL_BORDER,
                stroke_width=0.8,
            )
            bar.move_to(p_bot + UP * (h_bar / 2.0))
            bars.add(bar)
        bars[0].set_fill(VEC_COLOR, opacity=0.95)

        k_num = Integer(1, font_size=18, color=VEC_COLOR)
        sig_num = DecimalNumber(float(S_IMG[0]), num_decimal_places=2, font_size=16, color=K_HAT_COLOR)
        eng_num = DecimalNumber(100.0 * float(S_IMG[0] ** 2) / TOTAL_ENERGY, num_decimal_places=2, font_size=16, color=I_HAT_COLOR)
        dl_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    VGroup(Text("Rank k =", font_size=14, color=TEXT_COLOR), k_num).arrange(RIGHT, buff=0.10),
                    VGroup(MathTex(r"\sigma_k =", font_size=16, color=K_HAT_COLOR), sig_num).arrange(RIGHT, buff=0.10),
                    VGroup(Text("Energy % =", font_size=14, color=I_HAT_COLOR), eng_num).arrange(RIGHT, buff=0.10),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
                min_width=2.6,
            ),
            corner=DL,
            buff=0.2,
        )
        dr_panel = self.pin_hud(
            make_hud_panel(
                Text("Top-3 outer products capture 99.8% energy!", font_size=14, color=I_HAT_COLOR, weight=BOLD),
                stroke_color=I_HAT_COLOR,
            ),
            corner=DR,
            buff=0.2,
        )

        all_act1 = VGroup(
            title_panel, ur_panel, dl_panel, dr_panel,
            layer_grid, cum_grid, target_ref, lbl_layer, lbl_cum, lbl_ref,
            scree_axes, scree_title, bars,
        )
        self.play(FadeIn(all_act1), run_time=1.4)
        self.wait(2.0)

        for k in [2, 3, 4, 5, 6, 16]:
            layer_mat = rank_k_layer(k - 1)
            lmax = max(float(np.max(np.abs(layer_mat))), 0.1)
            cum_mat = rank_k_approx(k)
            energy_pct = 100.0 * float(np.sum(S_IMG[:k] ** 2)) / TOTAL_ENERGY

            update_heatmap_colors(layer_grid, layer_mat, -lmax, lmax)
            update_heatmap_colors(cum_grid, cum_mat, IMG_VMIN, IMG_VMAX)
            for idx in range(k):
                bars[idx].set_fill(I_HAT_COLOR if idx < k - 1 else VEC_COLOR, opacity=0.95)
            k_num.set_value(k).set_z_index(12)
            sig_num.set_value(float(S_IMG[k - 1])).set_z_index(12)
            eng_num.set_value(energy_pct).set_z_index(12)
            self.wait(2.5 if k <= 4 else 2.0)

        self.wait(2.8)
        self.play(FadeOut(all_act1), run_time=0.9)
        self.remove(all_act1)

    # -------------------------------------------------------------------------
    # Act 2: Eckart-Young Optimality & LoRA Compression
    # -------------------------------------------------------------------------
    def run_act2(self, is_standalone: bool = True):
        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Act 2: Eckart-Young Optimality & LoRA Compression", font_size=19, color=TEXT_COLOR, weight=BOLD),
                    MathTex(r"\|A - A_k\|_2 = \sigma_{k+1},\quad \|A - A_k\|_F = \sqrt{\sum_{i>k}\sigma_i^2}", font_size=14, color=SUBSPACE_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
            buff=0.2,
        )
        ur_panel = self.pin_hud(
            make_hud_panel(
                MathTex(r"\min_{\operatorname{rank}(B)\le k}\|A - B\|_{2,F} = \|A - A_k\|_{2,F}", font_size=18, color=VEC_COLOR),
            ),
            corner=UR,
            buff=0.2,
        )

        orig_grid = make_heatmap_grid(A_IMG, cell_size=0.165, vmin=IMG_VMIN, vmax=IMG_VMAX, border_color=VEC_COLOR).move_to(LEFT * 4.35 + DOWN * 0.05)
        trunc_grid = make_heatmap_grid(rank_k_approx(1), cell_size=0.165, vmin=IMG_VMIN, vmax=IMG_VMAX, border_color=I_HAT_COLOR).move_to(LEFT * 0.95 + DOWN * 0.05)
        lbl_orig = Text("Original A (16x16)", font_size=14, color=VEC_COLOR, weight=BOLD).next_to(orig_grid, UP, buff=0.14)
        lbl_trunc = Text("Optimal Rank-k A_k", font_size=14, color=I_HAT_COLOR, weight=BOLD).next_to(trunc_grid, UP, buff=0.14)

        # Error Bound Curve Plot
        err_axes = Axes(
            x_range=[0, 9, 1],
            y_range=[0, 14, 2],
            x_length=4.7,
            y_length=3.0,
            axis_config={"color": "#8892B0", "stroke_width": 1.5, "include_tip": False},
        ).move_to(RIGHT * 3.35 + DOWN * 0.1)
        err_title = Text("Exact Eckart-Young Error Bounds vs Rank k", font_size=13, color=MUTED_TEXT).next_to(err_axes, UP, buff=0.12)

        ks = list(range(1, MAX_RANK_SHOW + 1))
        spec_errs = [float(S_IMG[k]) for k in ks]
        frob_errs = [float(np.sqrt(np.sum(S_IMG[k:] ** 2))) for k in ks]

        spec_pts = [err_axes.c2p(k, spec_errs[idx]) for idx, k in enumerate(ks)]
        frob_pts = [err_axes.c2p(k, frob_errs[idx]) for idx, k in enumerate(ks)]
        spec_curve = VMobject(color=ERROR_COLOR, stroke_width=2.8).set_points_as_corners(spec_pts)
        frob_curve = VMobject(color=AREA_COLOR, stroke_width=2.8).set_points_as_corners(frob_pts)

        legend = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=ERROR_COLOR, stroke_width=3.5), MathTex(r"\|A-A_k\|_2=\sigma_{k+1}", font_size=14, color=ERROR_COLOR)).arrange(RIGHT, buff=0.1),
            VGroup(Line(ORIGIN, RIGHT * 0.35, color=AREA_COLOR, stroke_width=3.5), MathTex(r"\|A-A_k\|_F", font_size=14, color=AREA_COLOR)).arrange(RIGHT, buff=0.1),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(err_axes.c2p(6.4, 11.2))

        k_tracker = ValueTracker(1.0)

        def interp_err(arr: list[float], kf: float) -> float:
            kf = max(1.0, min(float(MAX_RANK_SHOW), kf))
            lo = int(math.floor(kf))
            hi = min(lo + 1, MAX_RANK_SHOW)
            frac = kf - lo
            return (1.0 - frac) * arr[lo - 1] + frac * arr[hi - 1]

        dot_spec = always_redraw(lambda: Dot(err_axes.c2p(k_tracker.get_value(), interp_err(spec_errs, k_tracker.get_value())), radius=0.07, color=ERROR_COLOR))
        dot_frob = always_redraw(lambda: Dot(err_axes.c2p(k_tracker.get_value(), interp_err(frob_errs, k_tracker.get_value())), radius=0.07, color=AREA_COLOR))
        cursor_line = always_redraw(lambda: DashedLine(err_axes.c2p(k_tracker.get_value(), 0), err_axes.c2p(k_tracker.get_value(), 13.0), color=VEC_COLOR, stroke_width=1.6))

        k_disp = Integer(1, font_size=17, color=VEC_COLOR)
        s_disp = DecimalNumber(spec_errs[0], num_decimal_places=3, font_size=16, color=ERROR_COLOR)
        f_disp = DecimalNumber(frob_errs[0], num_decimal_places=3, font_size=16, color=AREA_COLOR)
        dl_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    VGroup(Text("Rank k =", font_size=14, color=TEXT_COLOR), k_disp).arrange(RIGHT, buff=0.10),
                    VGroup(MathTex(r"\sigma_{k+1} =", font_size=16, color=ERROR_COLOR), s_disp).arrange(RIGHT, buff=0.10),
                    VGroup(MathTex(r"\|A-A_k\|_F =", font_size=15, color=AREA_COLOR), f_disp).arrange(RIGHT, buff=0.10),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
                min_width=2.7,
            ),
            corner=DL,
            buff=0.2,
        )

        lora_params = Integer(32, font_size=16, color=SUBSPACE_COLOR)
        lora_pct = DecimalNumber(12.5, num_decimal_places=1, font_size=16, color=I_HAT_COLOR)
        dr_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("LoRA Bottleneck: k(m+n) << mn", font_size=14, color=SUBSPACE_COLOR, weight=BOLD),
                    VGroup(Text("Params:", font_size=13, color=TEXT_COLOR), lora_params, Text("/ 256  (", font_size=13, color=MUTED_TEXT), lora_pct, Text("%)", font_size=13, color=I_HAT_COLOR)).arrange(RIGHT, buff=0.06),
                    Text("LLM d=4096, k=8 -> 0.39% params!", font_size=12, color=I_HAT_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
                stroke_color=SUBSPACE_COLOR,
            ),
            corner=DR,
            buff=0.2,
        )

        last_rank = [1]

        def sync_rank_display(_mob):
            kf = k_tracker.get_value()
            kr = max(1, min(MAX_RANK_SHOW, int(round(kf))))
            k_disp.set_value(kr).set_z_index(12)
            s_disp.set_value(interp_err(spec_errs, kf)).set_z_index(12)
            f_disp.set_value(interp_err(frob_errs, kf)).set_z_index(12)
            lora_params.set_value(kr * 2 * GRID_N).set_z_index(12)
            lora_pct.set_value(100.0 * (kr * 2 * GRID_N) / (GRID_N * GRID_N)).set_z_index(12)
            if kr != last_rank[0]:
                update_heatmap_colors(trunc_grid, rank_k_approx(kr), IMG_VMIN, IMG_VMAX)
                last_rank[0] = kr

        k_disp.add_updater(sync_rank_display)

        scene_objs = VGroup(
            title_panel, ur_panel, dl_panel, dr_panel,
            orig_grid, trunc_grid, lbl_orig, lbl_trunc,
            err_axes, err_title, spec_curve, frob_curve, legend,
            cursor_line, dot_spec, dot_frob,
        )
        self.play(FadeIn(scene_objs), run_time=1.4)
        self.wait(1.8)

        for target_k in [2.0, 3.0, 4.0, 6.0, 8.0]:
            self.play(k_tracker.animate.set_value(target_k), run_time=2.8, rate_func=smooth)
            self.wait(1.5)

        self.wait(2.2)
        k_disp.clear_updaters()
        dot_spec.clear_updaters()
        dot_frob.clear_updaters()
        cursor_line.clear_updaters()
        self.play(FadeOut(scene_objs), run_time=0.9)
        self.remove(scene_objs)

    # -------------------------------------------------------------------------
    # Act 3: Moore-Penrose Pseudo-Inverse (A^+ = V Sigma^+ U^T)
    # -------------------------------------------------------------------------
    def run_act3(self, is_standalone: bool = True):
        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Act 3: Moore-Penrose Pseudo-Inverse", font_size=19, color=TEXT_COLOR, weight=BOLD),
                    MathTex(r"A^+ = V \Sigma^+ U^\top \quad (\sigma_i \mapsto \sigma_i^{-1},\; 0 \mapsto 0)", font_size=14, color=SUBSPACE_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
            buff=0.2,
        )
        ur_panel = self.pin_hud(
            make_hud_panel(
                MathTex(r"AA^+A=A,\;\; A^+AA^+=A^+,\;\; (AA^+)^\top=AA^+,\;\; (A^+A)^\top=A^+A", font_size=14, color=VEC_COLOR),
            ),
            corner=UR,
            buff=0.2,
        )

        # Beat 1: Color-coded Algebraic Morph
        tex_map = {"A": TEXT_COLOR, "A^+": K_HAT_COLOR, "U": SUBSPACE_COLOR, r"\Sigma": VEC_COLOR, r"\Sigma^+": I_HAT_COLOR, "V": AREA_COLOR}
        eq_a = MathTex("A", "=", "U", r"\Sigma", "V", r"^\top", font_size=36)
        eq_a.set_color_by_tex_to_color_map(tex_map)
        eq_pinv = MathTex("A^+", "=", "V", r"\Sigma^+", "U", r"^\top", font_size=36)
        eq_pinv.set_color_by_tex_to_color_map(tex_map)
        eq_rule = MathTex(r"\Sigma^+_{ii} = \begin{cases} 1/\sigma_i, & \sigma_i > 0 \\ 0, & \sigma_i = 0 \end{cases}", font_size=24, color=I_HAT_COLOR)

        morph_group = VGroup(eq_a, eq_pinv, eq_rule).arrange(DOWN, buff=0.32).move_to(ORIGIN)
        morph_bg = make_hud_panel(morph_group, padding=0.30, stroke_color=K_HAT_COLOR)[0]

        self.play(FadeIn(title_panel), FadeIn(ur_panel), FadeIn(morph_bg), Write(eq_a), run_time=1.4)
        self.wait(1.4)
        self.play(TransformMatchingTex(eq_a.copy(), eq_pinv), run_time=2.6)
        self.play(Write(eq_rule), run_time=1.6)
        self.wait(2.8)
        self.play(FadeOut(morph_bg), FadeOut(eq_a), FadeOut(eq_pinv), FadeOut(eq_rule), run_time=0.8)
        self.remove(morph_bg, eq_a, eq_pinv, eq_rule)

        # Beat 2: Split Geometric Optimality (Overdetermined Min-Residual vs Underdetermined Min-Norm)
        left_c = LEFT * 3.15 + DOWN * 0.15
        right_c = RIGHT * 3.15 + DOWN * 0.15
        sc = 0.90
        ghost_l, fg_l = build_ghost_plane(2.4, 2.1, sc, left_c)
        ghost_r, fg_r = build_ghost_plane(2.4, 2.1, sc, right_c)

        lbl_l = make_hud_panel(Text("Overdetermined: Min Residual ||Ax - b||_2", font_size=13, color=K_HAT_COLOR, weight=BOLD), padding=0.09, stroke_color=K_HAT_COLOR).move_to(left_c + UP * 2.12)
        lbl_r = make_hud_panel(Text("Underdetermined: Min Norm ||x||_2", font_size=13, color=I_HAT_COLOR, weight=BOLD), padding=0.09, stroke_color=I_HAT_COLOR).move_to(right_c + UP * 2.12)

        # Left: C(A) line along [1.5, 0.75], target b=[1.0, 2.0], projection B_PROJ_OVER
        u_col = A_OVER_VEC / np.linalg.norm(A_OVER_VEC)
        ca_line = Line(left_c - np.append(u_col * 2.1 * sc, 0), left_c + np.append(u_col * 2.1 * sc, 0), color=K_HAT_COLOR, stroke_width=3.2)
        b_arr = safe_arrow_2d(left_c, B_OVER, sc, VEC_COLOR, 4.2)
        b_pt = left_c + np.append(B_OVER * sc, 0.0)
        bhat_pt = left_c + np.append(B_PROJ_OVER * sc, 0.0)

        s_over = ValueTracker(0.2)
        cand_pt_l = always_redraw(lambda: Dot(left_c + np.append(A_OVER_VEC * s_over.get_value() * sc, 0.0), radius=0.065, color=K_HAT_COLOR))
        cand_res_l = always_redraw(lambda: DashedLine(b_pt, left_c + np.append(A_OVER_VEC * s_over.get_value() * sc, 0.0), color=J_HAT_COLOR, stroke_width=2.6))
        ra_over = safe_right_angle(bhat_pt, left_c, b_pt, length=0.20, color=SUBSPACE_COLOR)

        # Right: Affine solution line X_UNDER_PINV + t * N_UNDER_DIR, min-norm x^+ in C(A^T)
        sol_line = Line(
            right_c + np.append((X_UNDER_PINV - 1.6 * N_UNDER_DIR) * sc, 0.0),
            right_c + np.append((X_UNDER_PINV + 1.6 * N_UNDER_DIR) * sc, 0.0),
            color=AREA_COLOR,
            stroke_width=3.2,
        )
        t_under = ValueTracker(1.2)
        x_cand_r = always_redraw(lambda: safe_arrow_2d(right_c, X_UNDER_PINV + t_under.get_value() * N_UNDER_DIR, sc, AREA_COLOR, 3.8))
        x_pinv_r = safe_arrow_2d(right_c, X_UNDER_PINV, sc, I_HAT_COLOR, 4.5)
        xpinv_pt = right_c + np.append(X_UNDER_PINV * sc, 0.0)
        ra_under = safe_right_angle(xpinv_pt, right_c, xpinv_pt + np.append(N_UNDER_DIR * sc, 0.0), length=0.20, color=SUBSPACE_COLOR)

        dl_panel = self.pin_hud(make_hud_panel(MathTex(r"\mathbf{b} - A\mathbf{x}^+ \perp \mathcal{C}(A)", font_size=16, color=K_HAT_COLOR), stroke_color=K_HAT_COLOR), corner=DL, buff=0.2)
        dr_panel = self.pin_hud(make_hud_panel(MathTex(r"\mathbf{x}^+ = A^+\mathbf{b} \in \mathcal{C}(A^\top) \perp \mathcal{N}(A)", font_size=16, color=I_HAT_COLOR), stroke_color=I_HAT_COLOR), corner=DR, buff=0.2)

        sub_objs = VGroup(
            ghost_l, fg_l, ghost_r, fg_r, lbl_l, lbl_r, dl_panel, dr_panel,
            ca_line, b_arr, cand_pt_l, cand_res_l, sol_line, x_cand_r, x_pinv_r,
        )
        self.play(FadeIn(sub_objs), run_time=1.4)
        self.wait(1.0)
        self.play(
            s_over.animate.set_value(X_OVER_PINV),
            t_under.animate.set_value(0.0),
            run_time=4.8,
            rate_func=smooth,
        )
        self.play(FadeIn(ra_over), FadeIn(ra_under), run_time=1.0)
        self.wait(3.2)

        cand_pt_l.clear_updaters()
        cand_res_l.clear_updaters()
        x_cand_r.clear_updaters()
        self.play(FadeOut(sub_objs), FadeOut(ra_over), FadeOut(ra_under), FadeOut(title_panel), FadeOut(ur_panel), run_time=0.9)
        self.remove(sub_objs, ra_over, ra_under, title_panel, ur_panel)

    # -------------------------------------------------------------------------
    # Act 4: Conditioning kappa(A) = sigma_max / sigma_min & rcond Noise Recovery
    # -------------------------------------------------------------------------
    def run_act4(self, is_standalone: bool = True):
        title_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    Text("Act 4: Conditioning & Truncated SVD (rcond) Recovery", font_size=19, color=TEXT_COLOR, weight=BOLD),
                    MathTex(r"\kappa_2(A) = \frac{\sigma_{\max}}{\sigma_{\min}} = 10^5,\quad \|\delta\mathbf{x}\|_2 \le \frac{\|\delta\mathbf{b}\|_2}{\sigma_{\min}}", font_size=14, color=ERROR_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
            ),
            corner=UL,
            buff=0.2,
        )
        ur_panel = self.pin_hud(
            make_hud_panel(
                MathTex(r"\sigma_1 = 10,\;\; \sigma_2 = 10^{-4},\;\; \|\delta\mathbf{b}\|_2 = 10^{-3}", font_size=18, color=VEC_COLOR),
            ),
            corner=UR,
            buff=0.2,
        )

        # Left Plane: Data space b vs b + delta b (almost invisible 1e-3 shift)
        left_c = LEFT * 3.15 + DOWN * 0.10
        right_c = RIGHT * 3.15 + DOWN * 0.10
        sc_l = 0.22
        sc_r = 0.25
        ghost_l, fg_l = build_ghost_plane(9.0, 9.0, sc_l, left_c)
        ghost_r, fg_r = build_ghost_plane(8.0, 8.0, sc_r, right_c)

        lbl_l = make_hud_panel(Text("RHS Space: Tiny Noise ||db|| = 1e-3", font_size=13, color=VEC_COLOR, weight=BOLD), padding=0.09, stroke_color=VEC_COLOR).move_to(left_c + UP * 2.15)
        lbl_r = make_hud_panel(Text("Solution Space: A^-1 Explodes vs rcond", font_size=13, color=ERROR_COLOR, weight=BOLD), padding=0.09, stroke_color=ERROR_COLOR).move_to(right_c + UP * 2.15)

        b_arrow = safe_arrow_2d(left_c, B_TRUE_ILL, sc_l, VEC_COLOR, 4.2)
        db_tip = left_c + np.append(B_TRUE_ILL * sc_l, 0.0)
        db_dot = Dot(db_tip, radius=0.08, color=ERROR_COLOR)
        db_ring = Circle(radius=0.24, color=ERROR_COLOR, stroke_width=2.0).move_to(db_tip)

        # Right Plane: True x_true, exploding naive A^-1(b+db) driven by ValueTracker, and rcond recovery
        x_true_arr = safe_arrow_2d(right_c, X_TRUE_ILL * 3.5, sc_r, I_HAT_COLOR, 4.4)
        exp_tracker = ValueTracker(0.0)

        def current_x_sol() -> np.ndarray:
            t = exp_tracker.get_value()
            if t <= 1.0:
                return (1.0 - t) * (X_TRUE_ILL * 3.5) + t * (X_TRUE_ILL * 3.5 + (X_NAIVE_ILL - X_TRUE_ILL) * 0.72)
            alpha = t - 1.0
            start = X_TRUE_ILL * 3.5 + (X_NAIVE_ILL - X_TRUE_ILL) * 0.72
            return (1.0 - alpha) * start + alpha * (X_RCOND_ILL * 3.5)

        sol_arr = always_redraw(lambda: safe_arrow_2d(right_c, current_x_sol(), sc_r, ERROR_COLOR if exp_tracker.get_value() < 1.5 else I_HAT_COLOR, 4.6))

        err_val = DecimalNumber(0.0, num_decimal_places=3, font_size=17, color=ERROR_COLOR)
        dl_panel = self.pin_hud(
            make_hud_panel(
                VGroup(
                    VGroup(MathTex(r"\|\mathbf{x}_{\mathrm{est}} - \mathbf{x}_{\mathrm{true}}\|_2 =", font_size=15, color=TEXT_COLOR), err_val).arrange(RIGHT, buff=0.10),
                    MathTex(r"\text{Gain} = \frac{10^{-3}}{10^{-4}} = 10^4\times \text{ amplification!}", font_size=14, color=ERROR_COLOR),
                ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
                min_width=3.2,
                stroke_color=ERROR_COLOR,
            ),
            corner=DL,
            buff=0.2,
        )
        dr_badge_1 = self.pin_hud(
            make_hud_panel(Text("Naive A^-1 amplifies noise by 10,000x!", font_size=14, color=ERROR_COLOR, weight=BOLD), stroke_color=ERROR_COLOR),
            corner=DR,
            buff=0.2,
        )

        def upd_err(mob: DecimalNumber):
            t = exp_tracker.get_value()
            if t <= 1.0:
                mob.set_value(10.0 * t).set_z_index(12)
            else:
                mob.set_value(10.0 * (1.0 - (t - 1.0))).set_z_index(12)

        err_val.add_updater(upd_err)

        act4_objs = VGroup(
            title_panel, ur_panel, dl_panel, dr_badge_1,
            ghost_l, fg_l, ghost_r, fg_r, lbl_l, lbl_r,
            b_arrow, db_dot, db_ring, x_true_arr, sol_arr,
        )
        self.play(FadeIn(act4_objs), run_time=1.4)
        self.wait(1.6)

        # Noise explosion along v_2
        self.play(exp_tracker.animate.set_value(1.0), Indicate(db_ring, color=ERROR_COLOR, scale_factor=1.5), run_time=4.2, rate_func=smooth)
        self.wait(2.4)

        # Apply Truncated SVD rcond=1e-2
        dr_badge_2 = self.pin_hud(
            make_hud_panel(Text("pinv(A, rcond=1e-2): clamps 1/sigma_2 -> 0 (Stable!)", font_size=14, color=I_HAT_COLOR, weight=BOLD), stroke_color=I_HAT_COLOR),
            corner=DR,
            buff=0.2,
        )
        self.play(FadeOut(dr_badge_1), FadeIn(dr_badge_2), run_time=0.5)
        self.play(exp_tracker.animate.set_value(2.0), run_time=4.0, rate_func=smooth)
        self.wait(2.8)

        err_val.clear_updaters()
        sol_arr.clear_updaters()
        self.play(
            FadeOut(VGroup(ur_panel, dl_panel, dr_badge_2, ghost_l, fg_l, ghost_r, fg_r, lbl_l, lbl_r, b_arrow, db_dot, db_ring, x_true_arr, sol_arr)),
            run_time=0.8,
        )

        # Master Summary Card
        summary_content = VGroup(
            Text("Sprint 14 Summary: Eckart-Young, Pseudo-Inverse & Conditioning", font_size=18, color=VEC_COLOR, weight=BOLD),
            MathTex(r"1.\;\;A = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top \;\implies\; \|A-A_k\|_2=\sigma_{k+1},\;\; \|A-A_k\|_F=\sqrt{\sum_{i>k}\sigma_i^2}", font_size=14, color=TEXT_COLOR),
            MathTex(r"2.\;\;\text{LoRA } \Delta W = B A \text{ cuts weights } k(m+n) \ll mn", font_size=14, color=SUBSPACE_COLOR),
            MathTex(r"3.\;\;A^+ = V\Sigma^+ U^\top \text{ yields min-residual } \& \text{ min-norm solutions}", font_size=14, color=K_HAT_COLOR),
            MathTex(r"4.\;\;\kappa_2(A) = \sigma_{\max}/\sigma_{\min};\;\; \text{Truncated SVD (rcond) prevents } 1/\sigma_{\min} \text{ blowup}", font_size=14, color=I_HAT_COLOR),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
        summary_panel = make_hud_panel(summary_content, padding=0.26, stroke_color=VEC_COLOR).move_to(ORIGIN)
        self.play(FadeIn(summary_panel), run_time=1.0)
        self.wait(3.8)
        self.play(FadeOut(summary_panel), FadeOut(title_panel), run_time=0.9)


# -----------------------------------------------------------------------------
# Modular Executable Scene Classes
# -----------------------------------------------------------------------------
class Act1Rank1OuterProducts(BaseEckartYoungPinvScene):
    """Standalone Act 1 scene."""

    def construct(self):
        self.run_act1(is_standalone=True)


class Act2EckartYoungAndLoRA(BaseEckartYoungPinvScene):
    """Standalone Act 2 scene."""

    def construct(self):
        self.run_act2(is_standalone=True)


class Act3MoorePenrosePinv(BaseEckartYoungPinvScene):
    """Standalone Act 3 scene."""

    def construct(self):
        self.run_act3(is_standalone=True)


class Act4ConditioningAndRcond(BaseEckartYoungPinvScene):
    """Standalone Act 4 scene."""

    def construct(self):
        self.run_act4(is_standalone=True)


class EckartYoungPinvScene(BaseEckartYoungPinvScene):
    """Master 4-act Sprint 14 production scene."""

    def construct(self):
        self.run_act1(is_standalone=False)
        self.run_act2(is_standalone=False)
        self.run_act3(is_standalone=False)
        self.run_act4(is_standalone=False)
