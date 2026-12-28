"""
Sprint 12: Dynamical Systems, Power Iteration & Cayley-Hamilton (ManimCE v0.18+)
Curriculum: Linear Algebra & Theoretical CS / Machine Learning Foundations
References: VMLS Ch. 9 | Murphy PML §7.4.6–7.4.7 | MML §4.2 | Kreyszig §8.2 | GATE CS/DA

This production script implements the 4-act pedagogical narrative:
- Act 1: Phase Portrait Swarm x_{t+1} = A x_t (40 trajectories, t = 0..8)
- Act 2: Power Iteration & Hotelling Deflation A_2 = A - lambda_1 v_1 v_1^T
- Act 3: Cayley-Hamilton p(A) = 0 & Matrix Powers (A^100, A^-1 in span{I, A})
- Act 4: Spectral Radius rho(A) (<1 vs >1) & Spectral Gap Mixing (0.98 vs 0.40)

Render Commands:
    Preview Low-Res:   manim -pql linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene
    Headless Low-Res:  manim -ql linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene
    Production Hi-Res: manim -pqh linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene
    Headless Hi-Res:   manim -qh linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py DynamicalSystemsPowerScene
    Single Act Test:   manim -ql linear_algebra/sprint_12_dynamical_systems_power/scene_dynamical_systems_power.py Act1PhasePortraitSwarm
"""

from __future__ import annotations

import math
import numpy as np
from manim import *

# -----------------------------------------------------------------------------
# Semantic Color Palette (Exact Sprint Contract)
# -----------------------------------------------------------------------------
I_HAT_COLOR = "#83C167"
J_HAT_COLOR = "#FC6255"
K_HAT_COLOR = "#58C4DD"
VEC_COLOR = "#FFFF00"
SUBSPACE_COLOR = "#29ABCA"
ERROR_COLOR = "#FF862F"
AREA_COLOR = "#9A72AC"

GHOST_COLOR = "#414868"
ORIGIN_COLOR = "#FFFFFF"
BG_COLOR = "#1C1C24"
PANEL_BORDER = "#414868"
TEXT_COLOR = "#ECEFF4"
MUTED_TEXT = "#7AA2F7"

# -----------------------------------------------------------------------------
# Dynamic NumPy Mathematical Constants & Pre-Flight Assertions
# -----------------------------------------------------------------------------
# Act 1: Dynamical System A = P Lambda P^-1 with |lambda_1| > |lambda_2|
P_DYN = np.array([[2.0, -1.0], [1.0, 3.0]], dtype=float)
P_DYN[:, 0] /= np.linalg.norm(P_DYN[:, 0])
P_DYN[:, 1] /= np.linalg.norm(P_DYN[:, 1])
EIGS_DYN = np.array([1.06, 0.35], dtype=float)
A_DYN = P_DYN @ np.diag(EIGS_DYN) @ np.linalg.inv(P_DYN)
V1_DYN = P_DYN[:, 0].copy()
V2_DYN = P_DYN[:, 1].copy()

N_SWARM = 40
N_STEPS = 8
_THETAS_SWARM = np.linspace(0.0, TAU, N_SWARM, endpoint=False) + 0.09
SWARM_X0 = np.column_stack([1.05 * np.cos(_THETAS_SWARM), 1.05 * np.sin(_THETAS_SWARM)])

# Act 2: Symmetric A for Power Iteration + Hotelling Deflation
A_SYM_DEFL = np.array([[2.1, 0.8], [0.8, 1.2]], dtype=float)
_eigs_s, _vecs_s = np.linalg.eigh(A_SYM_DEFL)
LAM1_DEFL = float(_eigs_s[1])
LAM2_DEFL = float(_eigs_s[0])
V1_DEFL = _vecs_s[:, 1].copy()
V2_DEFL = _vecs_s[:, 0].copy()
if V1_DEFL[0] < 0:
    V1_DEFL *= -1.0
if V2_DEFL[1] < 0:
    V2_DEFL *= -1.0
A_DEFLATED = A_SYM_DEFL - LAM1_DEFL * np.outer(V1_DEFL, V1_DEFL)

# Act 3: Cayley-Hamilton Matrix A_CH (Markov stochastic, eigs 1.0 and 0.5)
A_CH = np.array([[0.8, 0.3], [0.2, 0.7]], dtype=float)
TR_CH = float(np.trace(A_CH))
DET_CH = float(np.linalg.det(A_CH))


def cayley_hamilton_power_coeffs(tr: float, det: float, power: int) -> tuple[float, float]:
    """Compute (alpha, beta) such that A^power = alpha * I + beta * A via p(A)=0."""
    alpha, beta = 1.0, 0.0
    for _ in range(power):
        alpha, beta = -beta * det, alpha + beta * tr
    return alpha, beta


ALPHA_100, BETA_100 = cayley_hamilton_power_coeffs(TR_CH, DET_CH, 100)
A100_CH = ALPHA_100 * np.eye(2) + BETA_100 * A_CH
A_INV_CH = (TR_CH * np.eye(2) - A_CH) / DET_CH

# Act 4: Spectral Radius & Spectral Gap Mixing
RHO_VANISH = 0.85
RHO_EXPLODE = 1.08
GAP_SLOW = 0.98
GAP_FAST = 0.40

A_GAP_SLOW = np.diag([1.0, GAP_SLOW])
A_GAP_FAST = np.diag([1.0, GAP_FAST])

# Pre-flight mathematical assertions
assert np.allclose(np.linalg.matrix_power(A_DYN, N_STEPS), P_DYN @ np.diag(EIGS_DYN ** N_STEPS) @ np.linalg.inv(P_DYN), atol=1e-13)
assert abs(float(np.dot(V1_DEFL, V2_DEFL))) < 1e-14
assert float(np.linalg.norm(A_DEFLATED @ V1_DEFL)) < 1e-14
assert float(np.linalg.norm(A_DEFLATED @ V2_DEFL - LAM2_DEFL * V2_DEFL)) < 1e-14
assert float(np.linalg.norm(A_CH @ A_CH - TR_CH * A_CH + DET_CH * np.eye(2))) < 1e-14
assert float(np.linalg.norm(A100_CH - np.linalg.matrix_power(A_CH, 100))) < 1e-13
assert float(np.linalg.norm(A_INV_CH - np.linalg.inv(A_CH))) < 1e-14


# -----------------------------------------------------------------------------
# Geometric & HUD Helper Functions
# -----------------------------------------------------------------------------
def power_iteration_sequence(A: np.ndarray, b0: np.ndarray, steps: int) -> list[np.ndarray]:
    """Generate unit-normalized power iteration sequence b_0, b_1, ..., b_steps."""
    b = b0.astype(float) / float(np.linalg.norm(b0))
    seq = [b.copy()]
    for _ in range(steps):
        nxt = A @ b
        norm = float(np.linalg.norm(nxt))
        if norm < 1e-15:
            seq.append(b.copy())
            continue
        b = nxt / norm
        seq.append(b.copy())
    return seq


def safe_right_angle(
    p_origin: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    length: float = 0.22,
    color: str = SUBSPACE_COLOR,
    stroke_width: float = 2.2,
) -> VMobject:
    d1 = p1[:2] - p_origin[:2]
    d2 = p2[:2] - p_origin[:2]
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-4 or n2 < 1e-4:
        return VMobject()
    u1 = d1 / n1
    u2 = d2 / n2
    if abs(float(np.dot(u1, u2))) > 1e-3:
        return VMobject()
    l1 = Line(p_origin, p_origin + np.array([u1[0], u1[1], 0.0]))
    l2 = Line(p_origin, p_origin + np.array([u2[0], u2[1], 0.0]))
    return RightAngle(l1, l2, length=length, quadrant=(1, 1), color=color, stroke_width=stroke_width)


def make_hud_panel(
    content: Mobject,
    buff: float = 0.2,
    fill_color: str = BLACK,
    fill_opacity: float = 0.88,
    corner_radius: float = 0.1,
    stroke_color: str = PANEL_BORDER,
    stroke_width: float = 1.5,
    min_width: float = 0.0,
    min_height: float = 0.0,
) -> VGroup:
    w = max(content.width + 2.0 * buff, min_width)
    h = max(content.height + 2.0 * buff, min_height)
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


# -----------------------------------------------------------------------------
# Base Scene Class
# -----------------------------------------------------------------------------
class BaseDynamicalSystemsPowerScene(Scene):
    """Base 2D Scene providing ghost grids, HUD panels, and 4 modular acts."""

    def setup(self):
        super().setup()
        self.camera.background_color = BG_COLOR

    def create_ghost_plane(
        self,
        center: np.ndarray = ORIGIN,
        x_range=(-3, 3, 1),
        y_range=(-2.2, 2.2, 1),
        x_length: float = 6.6,
        y_length: float = 4.84,
    ) -> NumberPlane:
        plane = NumberPlane(
            x_range=list(x_range),
            y_range=list(y_range),
            x_length=x_length,
            y_length=y_length,
            background_line_style={
                "stroke_color": GHOST_COLOR,
                "stroke_width": 1.0,
                "stroke_opacity": 0.22,
            },
            faded_line_style={
                "stroke_color": GHOST_COLOR,
                "stroke_width": 0.5,
                "stroke_opacity": 0.12,
            },
            axis_config={"stroke_opacity": 0.30, "stroke_width": 1.0},
        ).move_to(center)
        plane.set_z_index(1)
        return plane

    def create_active_plane(
        self,
        center: np.ndarray = ORIGIN,
        x_range=(-3, 3, 1),
        y_range=(-2.2, 2.2, 1),
        x_length: float = 6.6,
        y_length: float = 4.84,
    ) -> NumberPlane:
        plane = NumberPlane(
            x_range=list(x_range),
            y_range=list(y_range),
            x_length=x_length,
            y_length=y_length,
            background_line_style={
                "stroke_color": TEAL_E,
                "stroke_width": 1.0,
                "stroke_opacity": 0.40,
            },
            faded_line_style={
                "stroke_color": TEAL_E,
                "stroke_width": 0.5,
                "stroke_opacity": 0.16,
            },
        ).move_to(center)
        plane.set_z_index(2)
        return plane

    def create_arrow(
        self,
        plane: NumberPlane,
        coords: np.ndarray,
        color: str,
        stroke_width: float = 3.4,
    ) -> Arrow:
        return Arrow(
            plane.c2p(0.0, 0.0),
            plane.c2p(float(coords[0]), float(coords[1])),
            buff=0,
            color=color,
            stroke_width=stroke_width,
            max_tip_length_to_length_ratio=0.22,
            max_stroke_width_to_length_ratio=5.0,
        )

    # -------------------------------------------------------------------------
    # Act 1: Phase Portrait Swarm x_{t+1} = A x_t (40 Vectors, t = 0..8)
    # -------------------------------------------------------------------------
    def run_act1(self):
        title_panel = make_hud_panel(
            VGroup(
                Text("Act 1: Phase Portrait Swarm x_{t+1} = A x_t", font_size=18, color=TEXT_COLOR, weight=BOLD),
                Text("40 trajectories snap onto dominant eigenvector v_1", font_size=13, color=MUTED_TEXT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        ).to_corner(UL, buff=0.2)

        ur_panel = make_hud_panel(
            MathTex(
                rf"A = P \Lambda P^{{-1}},\;\; \lambda_1 = {EIGS_DYN[0]:.2f} > \lambda_2 = {EIGS_DYN[1]:.2f}",
                font_size=16,
                color=TEXT_COLOR,
            )
        ).to_corner(UR, buff=0.2)

        center = DOWN * 0.1
        ghost = self.create_ghost_plane(center)
        plane = self.create_active_plane(center)

        line_v1 = DashedLine(plane.c2p(*(-2.6 * V1_DYN)), plane.c2p(*(2.6 * V1_DYN)), color=I_HAT_COLOR, stroke_width=2.2)
        line_v2 = DashedLine(plane.c2p(*(-2.0 * V2_DYN)), plane.c2p(*(2.0 * V2_DYN)), color=J_HAT_COLOR, stroke_width=1.8, stroke_opacity=0.65)
        lbl_v1 = MathTex(r"\mathbf{v}_1", font_size=17, color=I_HAT_COLOR).next_to(plane.c2p(*(1.85 * V1_DYN)), UR, buff=0.06)
        lbl_v2 = MathTex(r"\mathbf{v}_2", font_size=17, color=J_HAT_COLOR).next_to(plane.c2p(*(1.45 * V2_DYN)), UL, buff=0.06)

        # Compute full trajectories t = 0..8
        trajectories = [SWARM_X0.copy()]
        cur = SWARM_X0.copy()
        for _ in range(N_STEPS):
            cur = cur @ A_DYN.T
            trajectories.append(cur.copy())

        dots = VGroup(*[
            Dot(plane.c2p(float(pt[0]), float(pt[1])), radius=0.048, color=VEC_COLOR).set_z_index(6)
            for pt in trajectories[0]
        ])
        sample_indices = [2, 12, 22, 32]
        sample_arrows = VGroup(*[
            self.create_arrow(plane, trajectories[0][idx], SUBSPACE_COLOR, stroke_width=2.6).set_z_index(5)
            for idx in sample_indices
        ])

        step_num = Integer(0, font_size=18, color=VEC_COLOR).set_z_index(12)
        dl_panel = make_hud_panel(
            VGroup(MathTex(r"t =", font_size=17, color=TEXT_COLOR), step_num).arrange(RIGHT, buff=0.08),
            min_width=2.2,
        ).to_corner(DL, buff=0.2)

        dr_panel = make_hud_panel(
            MathTex(
                r"\mathbf{x}_t = c_1 \lambda_1^t \mathbf{v}_1 + c_2 \lambda_2^t \mathbf{v}_2",
                font_size=16,
                color=I_HAT_COLOR,
            ),
            stroke_color=I_HAT_COLOR,
        ).to_corner(DR, buff=0.2)

        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            FadeIn(ghost),
            Create(plane),
            run_time=1.1,
        )
        self.play(
            Create(line_v1),
            Create(line_v2),
            FadeIn(lbl_v1),
            FadeIn(lbl_v2),
            FadeIn(dots),
            FadeIn(sample_arrows),
            run_time=1.2,
        )
        self.wait(2.2)

        trails = VGroup()
        self.add(trails)
        for t in range(N_STEPS):
            nxt_pts = trajectories[t + 1]
            new_segs = VGroup(*[
                Line(
                    plane.c2p(float(trajectories[t][i, 0]), float(trajectories[t][i, 1])),
                    plane.c2p(float(nxt_pts[i, 0]), float(nxt_pts[i, 1])),
                    color=SUBSPACE_COLOR,
                    stroke_width=1.3,
                    stroke_opacity=0.55,
                ).set_z_index(3)
                for i in range(N_SWARM)
            ])
            target_dots = VGroup(*[
                Dot(plane.c2p(float(pt[0]), float(pt[1])), radius=0.048, color=I_HAT_COLOR if t >= 5 else VEC_COLOR).set_z_index(6)
                for pt in nxt_pts
            ])
            target_arrows = VGroup(*[
                self.create_arrow(plane, nxt_pts[idx], I_HAT_COLOR if t >= 5 else SUBSPACE_COLOR, stroke_width=2.6).set_z_index(5)
                for idx in sample_indices
            ])
            step_num.set_value(t + 1)
            step_num.set_z_index(12)
            self.play(
                Create(new_segs),
                Transform(dots, target_dots),
                Transform(sample_arrows, target_arrows),
                run_time=1.8,
                rate_func=smooth,
            )
            trails.add(new_segs)

        ratio_8 = (EIGS_DYN[1] / EIGS_DYN[0]) ** N_STEPS
        dr_verdict = make_hud_panel(
            MathTex(rf"(\lambda_2/\lambda_1)^8 \approx {ratio_8:.1e} \implies \mathbf{{x}}_8 \parallel \mathbf{{v}}_1", font_size=15, color=I_HAT_COLOR),
            stroke_color=I_HAT_COLOR,
        ).to_corner(DR, buff=0.2)
        self.play(Transform(dr_panel, dr_verdict), Indicate(line_v1, color=I_HAT_COLOR), run_time=1.6)
        self.wait(4.2)

        act1_objs = VGroup(
            ghost, plane, line_v1, line_v2, lbl_v1, lbl_v2,
            dots, sample_arrows, trails, title_panel, ur_panel, dl_panel, dr_panel,
        )
        self.play(FadeOut(act1_objs), run_time=0.9)

    # -------------------------------------------------------------------------
    # Act 2: Power Iteration & Hotelling Deflation (ValueTracker + RightAngle)
    # -------------------------------------------------------------------------
    def run_act2(self):
        title_panel = make_hud_panel(
            VGroup(
                Text("Act 2: Power Iteration & Hotelling Deflation", font_size=18, color=TEXT_COLOR, weight=BOLD),
                Text("Extract v_1 (PageRank), deflate A_2 = A - lam_1 v_1 v_1^T -> v_2", font_size=13, color=MUTED_TEXT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        ).to_corner(UL, buff=0.2)

        ur_panel = make_hud_panel(
            MathTex(r"\mathbf{b}_{k+1} = \frac{A\mathbf{b}_k}{\|A\mathbf{b}_k\|_2} \longrightarrow \mathbf{v}_1", font_size=16, color=VEC_COLOR),
            stroke_color=VEC_COLOR,
        ).to_corner(UR, buff=0.2)

        left_center = LEFT * 2.8 + DOWN * 0.15
        ghost = self.create_ghost_plane(left_center, x_range=(-2.2, 2.2, 1), y_range=(-2.2, 2.2, 1), x_length=4.4, y_length=4.4)
        plane = self.create_active_plane(left_center, x_range=(-2.2, 2.2, 1), y_range=(-2.2, 2.2, 1), x_length=4.4, y_length=4.4)
        r_unit = float(np.linalg.norm(plane.c2p(1.0, 0.0) - plane.c2p(0.0, 0.0)))
        unit_circ = DashedVMobject(Circle(radius=r_unit, color=GHOST_COLOR, stroke_width=2.0).move_to(plane.c2p(0, 0)), num_dashes=32)

        arr_v1 = self.create_arrow(plane, V1_DEFL, I_HAT_COLOR, stroke_width=2.6).set_opacity(0.75)
        arr_v2 = self.create_arrow(plane, V2_DEFL, J_HAT_COLOR, stroke_width=2.6).set_opacity(0.75)
        lbl_v1 = MathTex(r"\mathbf{v}_1", font_size=16, color=I_HAT_COLOR).next_to(plane.c2p(*V1_DEFL), UR, buff=0.06)
        lbl_v2 = MathTex(r"\mathbf{v}_2", font_size=16, color=J_HAT_COLOR).next_to(plane.c2p(*V2_DEFL), UL, buff=0.06)
        ra_marker = safe_right_angle(plane.c2p(0, 0), plane.c2p(*V1_DEFL), plane.c2p(*V2_DEFL), length=0.22, color=SUBSPACE_COLOR)

        # Start b_0 close to v_2 so sweep along S^1 is dramatic
        ang_v1 = math.atan2(float(V1_DEFL[1]), float(V1_DEFL[0]))
        ang_v2 = math.atan2(float(V2_DEFL[1]), float(V2_DEFL[0]))
        b0 = np.array([math.cos(ang_v2 - 0.16), math.sin(ang_v2 - 0.16)], dtype=float)
        seq1 = power_iteration_sequence(A_SYM_DEFL, b0, 7)

        theta_tracker = ValueTracker(math.atan2(float(seq1[0][1]), float(seq1[0][0])))
        b_arrow = always_redraw(
            lambda: self.create_arrow(
                plane,
                np.array([math.cos(theta_tracker.get_value()), math.sin(theta_tracker.get_value())]),
                VEC_COLOR,
                stroke_width=3.8,
            ).set_z_index(8)
        )

        # Right side telemetry & convergence plot
        err_axes = Axes(
            x_range=[0, 7, 1],
            y_range=[0.0, 1.5, 0.5],
            x_length=4.5,
            y_length=3.0,
            axis_config={"color": TEXT_COLOR, "stroke_width": 1.6, "include_tip": True},
        ).move_to(RIGHT * 3.2 + DOWN * 0.15)
        err_xlbl = MathTex(r"k", font_size=16, color=TEXT_COLOR).next_to(err_axes.x_axis, RIGHT, buff=0.08)
        err_ylbl = MathTex(r"\|\mathbf{b}_k - \mathbf{v}_1\|_2", font_size=15, color=VEC_COLOR).next_to(err_axes.y_axis, UP, buff=0.08)

        err_pts = [float(np.linalg.norm(b - V1_DEFL)) for b in seq1]
        err_dots = VGroup(*[Dot(err_axes.c2p(float(k), err_pts[k]), radius=0.06, color=VEC_COLOR) for k in range(len(seq1))])
        err_lines = VGroup(*[
            Line(err_axes.c2p(float(k), err_pts[k]), err_axes.c2p(float(k + 1), err_pts[k + 1]), color=VEC_COLOR, stroke_width=2.4)
            for k in range(len(seq1) - 1)
        ])

        err_num = DecimalNumber(err_pts[0], num_decimal_places=4, font_size=16, color=VEC_COLOR).set_z_index(12)
        err_num.add_updater(
            lambda m: (
                m.set_value(
                    float(np.linalg.norm(np.array([math.cos(theta_tracker.get_value()), math.sin(theta_tracker.get_value())]) - V1_DEFL))
                ),
                m.set_z_index(12),
            )
        )
        dl_panel = make_hud_panel(
            VGroup(MathTex(r"\|\mathbf{b}_k - \mathbf{v}_1\|_2 =", font_size=15, color=TEXT_COLOR), err_num).arrange(RIGHT, buff=0.08),
            min_width=3.2,
        ).to_corner(DL, buff=0.2)

        dr_panel = make_hud_panel(
            MathTex(rf"\lambda_1 = {LAM1_DEFL:.2f},\;\; \lambda_2 = {LAM2_DEFL:.2f}", font_size=15, color=I_HAT_COLOR),
            stroke_color=I_HAT_COLOR,
        ).to_corner(DR, buff=0.2)

        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            FadeIn(ghost),
            Create(plane),
            Create(unit_circ),
            Create(arr_v1),
            Create(arr_v2),
            FadeIn(lbl_v1),
            FadeIn(lbl_v2),
            Create(ra_marker),
            Create(err_axes),
            FadeIn(err_xlbl),
            FadeIn(err_ylbl),
            run_time=1.2,
        )
        self.add(b_arrow)
        self.play(FadeIn(err_dots[0]), run_time=0.4)
        self.wait(2.2)

        for k in range(len(seq1) - 1):
            nxt_ang = math.atan2(float(seq1[k + 1][1]), float(seq1[k + 1][0]))
            self.play(
                theta_tracker.animate.set_value(nxt_ang),
                Create(err_lines[k]),
                FadeIn(err_dots[k + 1]),
                run_time=1.05,
                rate_func=smooth,
            )
        self.wait(2.5)

        # Hotelling Deflation A_2 = A - lam_1 v_1 v_1^T -> snaps to orthogonal v_2
        err_num.clear_updaters()
        ur_defl = make_hud_panel(
            MathTex(r"A_2 = A - \lambda_1 \mathbf{v}_1 \mathbf{v}_1^\top \implies A_2 \mathbf{v}_1 = \mathbf{0},\;\; \mathbf{b}_k' \to \mathbf{v}_2", font_size=15, color=J_HAT_COLOR),
            stroke_color=J_HAT_COLOR,
        ).to_corner(UR, buff=0.2)

        # Reset b_0' near v_1 (small projection on v_2) and iterate A_2
        b0_p = np.array([math.cos(ang_v1 + 0.15), math.sin(ang_v1 + 0.15)], dtype=float)
        seq2 = power_iteration_sequence(A_DEFLATED, b0_p, 2)
        ang_b0p = math.atan2(float(b0_p[1]), float(b0_p[0]))
        ang_final_v2 = math.atan2(float(seq2[-1][1]), float(seq2[-1][0]))
        # Ensure shortest path toward +v2 or -v2 matches marker
        if np.dot(seq2[-1], V2_DEFL) < 0:
            ang_final_v2 = ang_v2

        defl_badge = make_hud_panel(
            MathTex(r"\mathbf{v}_1^\top \mathbf{v}_2 = 0 \;\text{(Deflation locked by RightAngle)}", font_size=15, color=SUBSPACE_COLOR),
            stroke_color=SUBSPACE_COLOR,
        ).to_corner(DR, buff=0.2)

        self.play(
            Transform(ur_panel, ur_defl),
            Transform(dr_panel, defl_badge),
            arr_v1.animate.set_opacity(0.32),
            theta_tracker.animate.set_value(ang_b0p),
            run_time=1.2,
        )
        self.wait(1.8)
        self.play(theta_tracker.animate.set_value(ang_final_v2), run_time=2.4, rate_func=smooth)
        self.play(Indicate(ra_marker, color=SUBSPACE_COLOR), Indicate(arr_v2, color=J_HAT_COLOR), run_time=1.6)
        self.wait(3.8)

        b_arrow.clear_updaters()
        act2_objs = VGroup(
            ghost, plane, unit_circ, arr_v1, arr_v2, lbl_v1, lbl_v2, ra_marker,
            b_arrow, err_axes, err_xlbl, err_ylbl, err_dots, err_lines,
            title_panel, ur_panel, dl_panel, dr_panel,
        )
        self.play(FadeOut(act2_objs), run_time=0.9)

    # -------------------------------------------------------------------------
    # Act 3: Cayley-Hamilton p(A) = 0 & Matrix Powers (Color-Coded Algebraic Morph)
    # -------------------------------------------------------------------------
    def run_act3(self):
        title_panel = make_hud_panel(
            VGroup(
                Text("Act 3: Cayley-Hamilton p(A) = 0 & Matrix Powers", font_size=18, color=TEXT_COLOR, weight=BOLD),
                Text("Every matrix satisfies its own characteristic polynomial", font_size=13, color=MUTED_TEXT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        ).to_corner(UL, buff=0.2)

        ur_panel = make_hud_panel(
            MathTex(
                rf"A = \begin{{bmatrix}} {A_CH[0,0]:.1f} & {A_CH[0,1]:.1f} \\ {A_CH[1,0]:.1f} & {A_CH[1,1]:.1f} \end{{bmatrix}},"
                rf"\;\operatorname{{Tr}}(A)={TR_CH:.1f},\;\det(A)={DET_CH:.1f}",
                font_size=15,
                color=TEXT_COLOR,
            )
        ).to_corner(UR, buff=0.2)

        # Color-coded algebraic morph using set_color_by_tex
        eq_char = MathTex(
            r"p(", r"\lambda", r") = ", r"\lambda^2", r" - ", r"\operatorname{Tr}(A)", r"\lambda", r" + ", r"\det(A)", r" = 0",
            font_size=26,
            color=TEXT_COLOR,
        ).move_to(UP * 1.4)
        eq_char.set_color_by_tex(r"\lambda", VEC_COLOR)
        eq_char.set_color_by_tex(r"\operatorname{Tr}", SUBSPACE_COLOR)
        eq_char.set_color_by_tex(r"\det", AREA_COLOR)

        eq_ch = MathTex(
            r"p(", r"A", r") = ", r"A^2", r" - ", r"\operatorname{Tr}(A)", r"A", r" + ", r"\det(A)", r"I", r" = 0",
            font_size=26,
            color=TEXT_COLOR,
        ).move_to(UP * 1.4)
        eq_ch.set_color_by_tex("A", I_HAT_COLOR)
        eq_ch.set_color_by_tex(r"\operatorname{Tr}", SUBSPACE_COLOR)
        eq_ch.set_color_by_tex(r"\det", AREA_COLOR)
        eq_ch.set_color_by_tex("I", K_HAT_COLOR)

        eq_collapse = MathTex(
            r"A^2", r" = ", r"\operatorname{Tr}(A)", r"A", r" - ", r"\det(A)", r"I",
            font_size=26,
            color=TEXT_COLOR,
        ).move_to(UP * 0.45)
        eq_collapse.set_color_by_tex("A", I_HAT_COLOR)
        eq_collapse.set_color_by_tex(r"\operatorname{Tr}", SUBSPACE_COLOR)
        eq_collapse.set_color_by_tex(r"\det", AREA_COLOR)
        eq_collapse.set_color_by_tex("I", K_HAT_COLOR)

        self.play(FadeIn(title_panel), FadeIn(ur_panel), Write(eq_char), run_time=1.4)
        self.wait(2.6)
        self.play(TransformMatchingTex(eq_char, eq_ch), run_time=1.6)
        self.wait(2.6)
        self.play(FadeIn(eq_collapse), run_time=1.2)
        self.wait(2.6)

        # Collapse A^100 and A^-1 into span{I, A}
        err_100 = float(np.linalg.norm(A100_CH - np.linalg.matrix_power(A_CH, 100)))
        err_inv = float(np.linalg.norm(A_INV_CH - np.linalg.inv(A_CH)))

        card_pow = make_hud_panel(
            VGroup(
                Text("High Matrix Power A^100", font_size=15, color=I_HAT_COLOR, weight=BOLD),
                MathTex(r"A^2 = 1.5 A - 0.5 I", font_size=15, color=TEXT_COLOR),
                MathTex(rf"A^{{100}} = {ALPHA_100:+.2f} I {BETA_100:+.2f} A \in \operatorname{{span}}\{{I, A\}}", font_size=15, color=VEC_COLOR),
                MathTex(rf"\|A^{{100}}_{{\text{{CH}}}} - A^{{100}}\|_F = {err_100:.1e}", font_size=14, color=I_HAT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.09),
            buff=0.2,
            stroke_color=I_HAT_COLOR,
        ).move_to(LEFT * 3.1 + DOWN * 1.15)

        card_inv = make_hud_panel(
            VGroup(
                Text("Zero-Elimination Inverse A^-1", font_size=15, color=SUBSPACE_COLOR, weight=BOLD),
                MathTex(r"A^{-1} = \frac{\operatorname{Tr}(A)I - A}{\det(A)}", font_size=16, color=TEXT_COLOR),
                MathTex(rf"A^{{-1}} = {TR_CH/DET_CH:.1f} I - {1.0/DET_CH:.1f} A", font_size=15, color=VEC_COLOR),
                MathTex(rf"\|A^{{-1}}_{{\text{{CH}}}} - A^{{-1}}\|_F = {err_inv:.1e}", font_size=14, color=SUBSPACE_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.09),
            buff=0.2,
            stroke_color=SUBSPACE_COLOR,
        ).move_to(RIGHT * 3.1 + DOWN * 1.15)

        dr_panel = make_hud_panel(
            MathTex(r"\text{GATE Shortcut: } \forall k \ge 2,\; A^k \in \operatorname{span}\{I, A\}", font_size=15, color=VEC_COLOR),
            stroke_color=VEC_COLOR,
        ).to_corner(DR, buff=0.2)

        self.play(FadeIn(card_pow), FadeIn(card_inv), FadeIn(dr_panel), run_time=1.4)
        self.wait(5.8)

        act3_objs = VGroup(title_panel, ur_panel, eq_ch, eq_collapse, card_pow, card_inv, dr_panel)
        self.play(FadeOut(act3_objs), run_time=0.9)

    # -------------------------------------------------------------------------
    # Act 4: Spectral Radius, Mixing Time & RNN Gradients
    # -------------------------------------------------------------------------
    def run_act4(self):
        title_panel = make_hud_panel(
            VGroup(
                Text("Act 4: Spectral Radius & Mixing Time Pathology", font_size=18, color=TEXT_COLOR, weight=BOLD),
                Text("RNN gradient blowup/decay & narrow spectral gap stall", font_size=13, color=MUTED_TEXT),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05)
        ).to_corner(UL, buff=0.2)

        ur_panel = make_hud_panel(
            MathTex(
                r"\rho(A) < 1 \text{ (vanish) vs } \rho(A) > 1 \text{ (explode)};\;\; \text{rate } \left|\frac{\lambda_2}{\lambda_1}\right|^k",
                font_size=15,
                color=TEXT_COLOR,
            )
        ).to_corner(UR, buff=0.2)

        # Left Axes: ||A^k x_0|| for rho = 0.85 vs rho = 1.08 (1.08^25 = 6.85 < 7.2)
        ax_left = Axes(
            x_range=[0, 25, 5],
            y_range=[0, 7.2, 1.5],
            x_length=4.7,
            y_length=3.3,
            axis_config={"color": TEXT_COLOR, "stroke_width": 1.6, "include_tip": True},
        ).move_to(LEFT * 3.15 + DOWN * 0.25)
        xl_lbl = MathTex(r"t", font_size=16, color=TEXT_COLOR).next_to(ax_left.x_axis, RIGHT, buff=0.08)
        yl_lbl = MathTex(r"\|A^t \mathbf{x}_0\|_2", font_size=15, color=TEXT_COLOR).next_to(ax_left.y_axis, UP, buff=0.08)

        # Right Axes: log10 ||b_k - v_1|| vs k for |lam2/lam1| = 0.98 vs 0.40
        ax_right = Axes(
            x_range=[0, 40, 10],
            y_range=[-16, 0.5, 4],
            x_length=4.7,
            y_length=3.3,
            axis_config={"color": TEXT_COLOR, "stroke_width": 1.6, "include_tip": True},
        ).move_to(RIGHT * 3.15 + DOWN * 0.25)
        xr_lbl = MathTex(r"k", font_size=16, color=TEXT_COLOR).next_to(ax_right.x_axis, RIGHT, buff=0.08)
        yr_lbl = MathTex(r"\log_{10}\|\mathbf{b}_k - \mathbf{v}_1\|_2", font_size=15, color=VEC_COLOR).next_to(ax_right.y_axis, UP, buff=0.08)

        k_tracker = ValueTracker(0.5)

        curve_vanish = always_redraw(
            lambda: ax_left.plot(
                lambda t: RHO_VANISH ** t,
                x_range=[0.0, min(25.0, max(0.5, k_tracker.get_value() * 25.0 / 40.0)), 0.5],
                color=SUBSPACE_COLOR,
                stroke_width=2.8,
            )
        )
        curve_explode = always_redraw(
            lambda: ax_left.plot(
                lambda t: RHO_EXPLODE ** t,
                x_range=[0.0, min(25.0, max(0.5, k_tracker.get_value() * 25.0 / 40.0)), 0.5],
                color=ERROR_COLOR,
                stroke_width=2.8,
            )
        )
        curve_slow = always_redraw(
            lambda: ax_right.plot(
                lambda k: k * math.log10(GAP_SLOW),
                x_range=[0.0, max(0.5, k_tracker.get_value()), 0.5],
                color=ERROR_COLOR,
                stroke_width=2.8,
            )
        )
        curve_fast = always_redraw(
            lambda: ax_right.plot(
                lambda k: max(-15.8, k * math.log10(GAP_FAST)),
                x_range=[0.0, max(0.5, k_tracker.get_value()), 0.5],
                color=I_HAT_COLOR,
                stroke_width=2.8,
            )
        )

        dl_panel = make_hud_panel(
            VGroup(
                MathTex(rf"\rho={RHO_EXPLODE:.2f} > 1 \;\text{{(explode)}}", font_size=14, color=ERROR_COLOR),
                MathTex(rf"\rho={RHO_VANISH:.2f} < 1 \;\text{{(vanish)}}", font_size=14, color=SUBSPACE_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
        ).to_corner(DL, buff=0.2)

        dr_panel = make_hud_panel(
            VGroup(
                MathTex(rf"|\lambda_2/\lambda_1|={GAP_SLOW:.2f} \;\text{{(slow mixing)}}", font_size=14, color=ERROR_COLOR),
                MathTex(rf"|\lambda_2/\lambda_1|={GAP_FAST:.2f} \;\text{{(fast mixing)}}", font_size=14, color=I_HAT_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.05),
        ).to_corner(DR, buff=0.2)

        self.play(
            FadeIn(title_panel),
            FadeIn(ur_panel),
            FadeIn(dl_panel),
            FadeIn(dr_panel),
            Create(ax_left),
            Create(ax_right),
            FadeIn(xl_lbl),
            FadeIn(yl_lbl),
            FadeIn(xr_lbl),
            FadeIn(yr_lbl),
            run_time=1.2,
        )
        self.wait(2.2)
        self.add(curve_vanish, curve_explode, curve_slow, curve_fast)
        self.play(k_tracker.animate.set_value(40.0), run_time=7.5, rate_func=linear)
        self.wait(4.2)

        for mob in [curve_vanish, curve_explode, curve_slow, curve_fast]:
            mob.clear_updaters()

        act4_plots = VGroup(
            ax_left, ax_right, xl_lbl, yl_lbl, xr_lbl, yr_lbl,
            curve_vanish, curve_explode, curve_slow, curve_fast, dl_panel, dr_panel,
        )
        self.play(FadeOut(act4_plots), run_time=0.8)

        summary_card = make_hud_panel(
            VGroup(
                Text("Sprint 12 Summary: Dynamical Systems & Power", font_size=18, color=VEC_COLOR, weight=BOLD),
                MathTex(r"1.\;\;A^t = P \Lambda^t P^{-1}:\; |\lambda_1| > |\lambda_2| \implies \mathbf{x}_t \to \operatorname{span}(\mathbf{v}_1)", font_size=15, color=TEXT_COLOR),
                MathTex(r"2.\;\;\mathbf{b}_{k+1} = \frac{A\mathbf{b}_k}{\|A\mathbf{b}_k\|_2} \to \mathbf{v}_1;\;\; A_2 = A - \lambda_1\mathbf{v}_1\mathbf{v}_1^\top \to \mathbf{v}_2 \perp \mathbf{v}_1", font_size=15, color=I_HAT_COLOR),
                MathTex(r"3.\;\;p(A) = 0 \implies A^{100}, A^{-1} \in \operatorname{span}\{I, A\} \;\text{(Cayley--Hamilton)}", font_size=15, color=SUBSPACE_COLOR),
                MathTex(r"4.\;\;\rho(A) < 1 \text{ vanishes},\; \rho(A) > 1 \text{ explodes};\;\; \text{gap } 1 - |\lambda_2/\lambda_1| \text{ sets mixing}", font_size=15, color=ERROR_COLOR),
            ).arrange(DOWN, aligned_edge=LEFT, buff=0.14),
            buff=0.24,
            stroke_color=VEC_COLOR,
        ).move_to(ORIGIN)

        self.play(FadeIn(summary_card), run_time=1.0)
        self.wait(5.2)
        self.play(FadeOut(VGroup(summary_card, title_panel, ur_panel)), run_time=0.8)


# -----------------------------------------------------------------------------
# Standalone Single-Act & Master Scene Classes
# -----------------------------------------------------------------------------
class Act1PhasePortraitSwarm(BaseDynamicalSystemsPowerScene):
    def construct(self):
        self.run_act1()


class Act2PowerIterationDeflation(BaseDynamicalSystemsPowerScene):
    def construct(self):
        self.run_act2()


class Act3CayleyHamiltonPowers(BaseDynamicalSystemsPowerScene):
    def construct(self):
        self.run_act3()


class Act4SpectralRadiusMixing(BaseDynamicalSystemsPowerScene):
    def construct(self):
        self.run_act4()


class DynamicalSystemsPowerScene(BaseDynamicalSystemsPowerScene):
    def construct(self):
        self.run_act1()
        self.run_act2()
        self.run_act3()
        self.run_act4()
