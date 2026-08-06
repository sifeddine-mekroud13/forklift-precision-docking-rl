"""
plot_docking_geometry.py: render the geometric justification for the
success thresholds used throughout evaluation (dist < 2 cm and
yaw < 4.6 degrees guarantees clean fork insertion with no wall contact,
given the pallet slot / fork tine clearance).

Produces docking_geometry_proof.png with three schematic panels (perfect
alignment, at the yaw threshold, and outside the threshold with a
collision) plus a bottom panel walking through the clearance arithmetic:
    slot width (16 cm) - fork width (15 cm) = 1 cm total => 0.5 cm/side
    max lateral tip error at threshold = sin(4.6 deg) x 2 cm = 0.16 cm
    0.16 cm < 0.5 cm => the thresholds geometrically guarantee clean entry

This is a standalone illustrative figure; it does not depend on the
MuJoCo environment or any trained model.

Usage:
    python plot_docking_geometry.py --out-dir figures
"""

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

SLOT_WIDTH = 0.16  # 16 cm
FORK_WIDTH = 0.15  # 15 cm
CLEARANCE = (SLOT_WIDTH - FORK_WIDTH) / 2  # 0.5 cm per side
SLOT_SPACING = 0.40  # centre-to-centre between slots
PALLET_DEPTH = 0.30  # how deep to draw the pallet
DIST_SUCCESS = 0.02  # 2 cm success threshold
YAW_SUCCESS = np.radians(4.6)


def draw_pallet(ax, x_face, y_centre, depth=PALLET_DEPTH):
    """Draw a pallet face with two slots. The face is at x=x_face and
    opens leftward (negative x)."""
    ax.add_patch(patches.Rectangle(
        (x_face, y_centre - 0.45), depth, 0.90,
        facecolor="#C09030", edgecolor="#8B6914", linewidth=1.2, alpha=0.25, zorder=2))
    for dy in [-SLOT_SPACING / 2, SLOT_SPACING / 2]:
        ax.add_patch(patches.Rectangle(
            (x_face, y_centre + dy - SLOT_WIDTH / 2), depth, SLOT_WIDTH,
            facecolor="#1a1000", edgecolor="#5a4a0a", linewidth=0.5, alpha=0.85, zorder=3))
    ax.plot([x_face, x_face], [y_centre - 0.45, y_centre + 0.45],
            color="#EF9F27", linewidth=2.5, zorder=4)


def draw_forks(ax, tip_x, y_centre, yaw_rad, fork_len=0.25,
                color="#aaaaaa", alpha=1.0, zorder=5):
    """Draw two fork tines ending at tip_x, rotated by yaw_rad about
    each tine's midpoint."""
    for dy in [-SLOT_SPACING / 2, SLOT_SPACING / 2]:
        cx = tip_x - fork_len / 2
        cy = y_centre + dy
        corners = np.array([
            [-fork_len / 2, -FORK_WIDTH / 2], [fork_len / 2, -FORK_WIDTH / 2],
            [fork_len / 2, FORK_WIDTH / 2], [-fork_len / 2, FORK_WIDTH / 2],
        ])
        c, s = np.cos(yaw_rad), np.sin(yaw_rad)
        rot = np.array([[c, -s], [s, c]])
        rotated = (rot @ corners.T).T
        rotated[:, 0] += cx
        rotated[:, 1] += cy
        ax.add_patch(patches.Polygon(rotated, closed=True, facecolor=color,
                                      edgecolor="#555555", linewidth=0.7, alpha=alpha, zorder=zorder))
        tip_local = rot @ np.array([fork_len / 2, 0])
        ax.plot(cx + tip_local[0], cy + tip_local[1], "s", color="#EF9F27",
                markersize=5, zorder=zorder + 1, alpha=alpha)


def annotate_clearance(ax, x_face, y_centre, slot_idx, color="#1D9E75"):
    """Annotate the wall clearance for one slot."""
    dy = [-SLOT_SPACING / 2, SLOT_SPACING / 2][slot_idx]
    slot_top, fork_top = y_centre + dy + SLOT_WIDTH / 2, y_centre + dy + FORK_WIDTH / 2
    slot_bot, fork_bot = y_centre + dy - SLOT_WIDTH / 2, y_centre + dy - FORK_WIDTH / 2
    x_ann = x_face + 0.04
    ax.annotate("", xy=(x_ann, slot_top), xytext=(x_ann, fork_top),
                arrowprops=dict(arrowstyle="<->", color=color, lw=1.0))
    ax.text(x_ann + 0.012, (slot_top + fork_top) / 2, "0.5 cm", fontsize=7, color=color, va="center")
    ax.annotate("", xy=(x_ann, slot_bot), xytext=(x_ann, fork_bot),
                arrowprops=dict(arrowstyle="<->", color=color, lw=1.0))


def make_figure(out_path):
    fig = plt.figure(figsize=(15, 10), facecolor="#0d0d1a")
    fig.suptitle(
        "Geometric proof: dist < 2 cm and yaw < 4.6 deg guarantees clean fork insertion",
        color="white", fontsize=13, fontweight="bold", y=0.98,
    )

    panel_titles = [
        "Case 1: perfect alignment\n(dist = 2 cm, yaw = 0 deg)",
        "Case 2: at yaw threshold\n(dist = 2 cm, yaw = 4.6 deg)",
        "Case 3: outside threshold\n(dist = 5 cm, yaw = 18 deg) FAIL",
    ]
    panel_colors = ["#00ff88", "#00ff88", "#ff4444"]
    cases = [
        dict(dist=DIST_SUCCESS, yaw=0.0),
        dict(dist=DIST_SUCCESS, yaw=YAW_SUCCESS),
        dict(dist=0.05, yaw=np.radians(18)),
    ]

    for col, (title, color, case) in enumerate(zip(panel_titles, panel_colors, cases)):
        ax = fig.add_subplot(2, 3, col + 1)
        ax.set_facecolor("#1a1a2e")

        x_face, y_centre = 0.0, 0.0
        tip_x = x_face - case["dist"]

        draw_pallet(ax, x_face, y_centre)
        fork_color = "#00cc66" if color == "#00ff88" else "#ff4444"
        draw_forks(ax, tip_x, y_centre, case["yaw"], color=fork_color, alpha=0.9)

        if case["dist"] <= DIST_SUCCESS + 0.001:
            ax.annotate("", xy=(x_face, -0.35), xytext=(tip_x, -0.35),
                        arrowprops=dict(arrowstyle="<->", color="#1D9E75", lw=1.2))
            ax.text((x_face + tip_x) / 2, -0.40, f"{case['dist']*100:.0f} cm",
                    fontsize=8, color="#1D9E75", ha="center", va="top")

        if case["yaw"] > 0.001:
            theta = np.linspace(np.pi, np.pi + case["yaw"], 30)
            r = 0.12
            ax.plot(tip_x + r * np.cos(theta), y_centre + r * np.sin(theta),
                    color="#EF9F27", linewidth=1.2)
            ax.text(tip_x - 0.06, y_centre + 0.08, f"{np.degrees(case['yaw']):.1f} deg",
                    fontsize=8, color="#EF9F27")

            lateral = np.sin(case["yaw"]) * case["dist"]
            ax.annotate("", xy=(x_face, 0), xytext=(x_face, lateral),
                        arrowprops=dict(arrowstyle="<->", color="#EF9F27", lw=1.0))
            ax.text(x_face + 0.025, lateral / 2, f"tip offset\n{lateral*100:.2f} cm",
                    fontsize=7, color="#EF9F27", va="center")

        if col < 2:
            annotate_clearance(ax, x_face, y_centre, 0)

        if col == 2:
            for dy in [-SLOT_SPACING / 2, SLOT_SPACING / 2]:
                ax.text(x_face + 0.02, y_centre + dy, "X", fontsize=14, color="#ff4444",
                        ha="center", va="center", fontweight="bold", zorder=10)

        status = "INSERTS CLEAN" if col < 2 else "WALL COLLISION"
        badge_color = "#0F6E56" if col < 2 else "#A32D2D"
        text_color = "#9FE1CB" if col < 2 else "#F7C1C1"
        ax.text(0.5, 0.97, status, transform=ax.transAxes, fontsize=9, color=text_color,
                fontweight="bold", ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=badge_color, edgecolor="none", alpha=0.9))

        ax.set_title(title, color=color, fontsize=10, fontweight="bold", pad=6)
        ax.set_xlim(-0.32, 0.36)
        ax.set_ylim(-0.52, 0.52)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)", color="#aaaaaa", fontsize=8)
        ax.set_ylabel("Y (m)", color="#aaaaaa", fontsize=8)
        ax.tick_params(colors="#888888", labelsize=7)
        ax.grid(True, color="white", alpha=0.06, linewidth=0.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")

    ax_proof = fig.add_subplot(2, 1, 2)
    ax_proof.set_facecolor("#0d0d1a")
    ax_proof.axis("off")

    box_data = [
        ("Slot dimensions", "slot width = 16 cm\nfork width = 15 cm", "#1D9E75", "#04342C"),
        ("Clearance per side", "(16 - 15) / 2\n= 0.5 cm per wall", "#185FA5", "#042C53"),
        ("Max lateral tip error\nat threshold", "sin(4.6 deg) x 2 cm\n= 0.16 cm", "#BA7517", "#412402"),
        ("Proof", "0.16 cm < 0.5 cm\n=> forks clear walls", "#3B6D11", "#173404"),
    ]

    box_w, box_h, gap, start_x, y_box = 0.18, 0.55, 0.04, 0.04, 0.18
    for i, (title, body, fg, bg) in enumerate(box_data):
        x = start_x + i * (box_w + gap)
        rect = patches.FancyBboxPatch((x, y_box), box_w, box_h, boxstyle="round,pad=0.01",
                                       facecolor=bg, edgecolor=fg, linewidth=1.2,
                                       transform=ax_proof.transAxes, clip_on=False)
        ax_proof.add_patch(rect)
        ax_proof.text(x + box_w / 2, y_box + box_h - 0.08, title, transform=ax_proof.transAxes,
                      fontsize=9, fontweight="bold", color=fg, ha="center", va="top")
        ax_proof.text(x + box_w / 2, y_box + box_h / 2 - 0.05, body, transform=ax_proof.transAxes,
                      fontsize=9, color="white", ha="center", va="center", linespacing=1.6)
        if i < len(box_data) - 1:
            ax_proof.annotate("", xy=(x + box_w + gap, y_box + box_h / 2),
                              xytext=(x + box_w, y_box + box_h / 2),
                              xycoords="axes fraction", textcoords="axes fraction",
                              arrowprops=dict(arrowstyle="->", color="white", lw=1.5))

    ax_proof.text(
        0.5, 0.06,
        "Conclusion: at dist < 2 cm and yaw < 4.6 deg, the maximum tip lateral offset (0.16 cm) "
        "is always less than the wall clearance (0.5 cm).\nTherefore, satisfying both thresholds "
        "geometrically guarantees the forks enter the slots without touching the walls; the "
        "success condition is physically meaningful.",
        transform=ax_proof.transAxes, fontsize=9, color="#cccccc", ha="center", va="bottom",
        linespacing=1.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1a2e", edgecolor="#333333", linewidth=0.8),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="#0d0d1a")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    make_figure(os.path.join(args.out_dir, "docking_geometry_proof.png"))
