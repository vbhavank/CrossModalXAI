"""
Visualization Module
====================
Produces rich visual explanations:
  - Per-phrase spatial heatmaps overlaid on video frames
  - Temporal attention profiles
  - Grounding quality summary dashboard
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import cv2
from typing import List, Optional, Tuple
from scipy.ndimage import zoom

from .grounding import GroundingMap, CMGEExplanation, GroundingCategory
from .phrase_extractor import PhraseType


# Color scheme for grounding categories
CATEGORY_COLORS = {
    GroundingCategory.WELL_GROUNDED: "#27ae60",
    GroundingCategory.PARTIALLY_GROUNDED: "#f39c12",
    GroundingCategory.MISGROUNDED: "#e74c3c",
    GroundingCategory.UNGROUNDED: "#95a5a6",
}

PHRASE_TYPE_MARKERS = {
    PhraseType.ENTITY: "s",      # square
    PhraseType.ACTION: "^",      # triangle
    PhraseType.ATTRIBUTE: "o",   # circle
}


def extract_video_frames(
    video_path: str, max_frames: int = 32, target_size: Optional[Tuple[int, int]] = None
) -> Tuple[List[np.ndarray], List[int]]:
    """Extract evenly-spaced frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        raise ValueError(f"Video has no frames: {video_path}")

    # Evenly sample frame indices
    indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)

    frames = []
    frame_indices = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if target_size:
                frame_rgb = cv2.resize(frame_rgb, target_size)
            frames.append(frame_rgb)
            frame_indices.append(int(idx))

    cap.release()
    return frames, frame_indices


def visualize_phrase_grounding(
    explanation: CMGEExplanation,
    video_frames: List[np.ndarray],
    output_dir: str,
    top_k_phrases: int = 8,
    colormap: str = "jet",
    alpha: float = 0.5,
):
    """
    Produce per-phrase grounding visualizations.
    For each phrase, show the spatial heatmap on the most-attended frame.
    """
    os.makedirs(output_dir, exist_ok=True)

    gmaps = explanation.grounding_maps[:top_k_phrases]
    cmap = plt.get_cmap(colormap)

    for i, gmap in enumerate(gmaps):
        # Find the most-attended frame
        tp = gmap.temporal_profile
        best_frame_idx = int(np.argmax(tp))

        if best_frame_idx >= len(video_frames) or best_frame_idx >= len(gmap.spatial_maps):
            continue

        frame = video_frames[min(best_frame_idx, len(video_frames) - 1)]
        smap = gmap.spatial_maps[min(best_frame_idx, len(gmap.spatial_maps) - 1)]

        # Upscale spatial map to frame size
        fh, fw = frame.shape[:2]
        smap_up = zoom(smap, (fh / smap.shape[0], fw / smap.shape[1]), order=1)
        smap_up = np.clip(smap_up, 0, 1)

        # Create overlay
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Original frame
        axes[0].imshow(frame)
        axes[0].set_title("Original Frame", fontsize=12)
        axes[0].axis("off")

        # Heatmap overlay
        axes[1].imshow(frame)
        heatmap = axes[1].imshow(smap_up, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
        color = CATEGORY_COLORS[gmap.category]
        axes[1].set_title(
            f'"{gmap.phrase.text}" [{gmap.phrase.phrase_type.value}]\n'
            f"Confidence: {gmap.confidence:.3f} | {gmap.category.value}",
            fontsize=11, color=color, fontweight="bold",
        )
        axes[1].axis("off")
        plt.colorbar(heatmap, ax=axes[1], fraction=0.046, pad=0.04)

        # Temporal profile
        frames_x = np.arange(len(tp))
        axes[2].fill_between(frames_x, tp, alpha=0.3, color="#3498db")
        axes[2].plot(frames_x, tp, color="#2c3e50", linewidth=1.5)
        t_start, t_end = gmap.temporal_interval
        axes[2].axvspan(t_start, t_end, alpha=0.15, color="#e74c3c", label="Grounded interval")
        axes[2].axvline(best_frame_idx, color="#e74c3c", linestyle="--", alpha=0.7, label="Peak frame")
        axes[2].set_xlabel("Frame Index", fontsize=10)
        axes[2].set_ylabel("Attention Mass", fontsize=10)
        axes[2].set_title("Temporal Profile", fontsize=12)
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        safe_text = "".join(c if c.isalnum() else "_" for c in gmap.phrase.text[:30])
        fig.savefig(
            os.path.join(output_dir, f"phrase_{i:02d}_{safe_text}.png"),
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)


def visualize_summary_dashboard(
    explanation: CMGEExplanation,
    video_frames: List[np.ndarray],
    output_path: str,
):
    """
    Produce a single-image summary dashboard showing:
    - Annotated response text with phrase colors
    - Grounding category distribution
    - Confidence histogram
    - Top phrases with their spatial maps
    """
    gmaps = explanation.grounding_maps
    if not gmaps:
        return

    fig = plt.figure(figsize=(20, 14))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3)

    # ── 1. Annotated response (top row, full width) ──
    ax_text = fig.add_subplot(gs[0, :])
    ax_text.axis("off")

    # Build annotated text
    text_parts = []
    text_parts.append(f"Query: {explanation.query}\n\n")
    text_parts.append(f"Response: {explanation.response}\n\n")
    text_parts.append("Phrases:\n")
    for gmap in gmaps:
        color = CATEGORY_COLORS[gmap.category]
        marker = "■" if gmap.phrase.phrase_type == PhraseType.ENTITY else (
            "▲" if gmap.phrase.phrase_type == PhraseType.ACTION else "●"
        )
        text_parts.append(
            f'  {marker} "{gmap.phrase.text}" '
            f"({gmap.phrase.phrase_type.value}) — "
            f"conf={gmap.confidence:.3f} [{gmap.category.value}]\n"
        )

    full_text = "".join(text_parts)
    ax_text.text(
        0.02, 0.98, full_text, transform=ax_text.transAxes,
        fontsize=9, verticalalignment="top", fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#bdc3c7", alpha=0.9),
    )
    ax_text.set_title(
        f"CMGE Explanation — Response Grounding Score: {explanation.response_grounding_score:.3f}",
        fontsize=14, fontweight="bold", pad=10,
    )

    # ── 2. Grounding category pie chart ──
    ax_pie = fig.add_subplot(gs[1, 0])
    categories = [gc.value for gc in GroundingCategory]
    counts = [
        sum(1 for gm in gmaps if gm.category == gc)
        for gc in GroundingCategory
    ]
    colors = [CATEGORY_COLORS[gc] for gc in GroundingCategory]
    nonzero = [(c, cnt, col) for c, cnt, col in zip(categories, counts, colors) if cnt > 0]
    if nonzero:
        ax_pie.pie(
            [x[1] for x in nonzero],
            labels=[x[0].replace("_", "\n") for x in nonzero],
            colors=[x[2] for x in nonzero],
            autopct="%1.0f%%", textprops={"fontsize": 8},
        )
    ax_pie.set_title("Category Distribution", fontsize=11)

    # ── 3. Confidence histogram ──
    ax_hist = fig.add_subplot(gs[1, 1])
    confs = [gm.confidence for gm in gmaps]
    ax_hist.hist(confs, bins=15, color="#3498db", edgecolor="white", alpha=0.8)
    ax_hist.axvline(np.mean(confs), color="#e74c3c", linestyle="--", label=f"Mean={np.mean(confs):.3f}")
    ax_hist.set_xlabel("Confidence", fontsize=10)
    ax_hist.set_ylabel("Count", fontsize=10)
    ax_hist.set_title("Confidence Distribution", fontsize=11)
    ax_hist.legend(fontsize=8)

    # ── 4. Confidence by phrase type ──
    ax_type = fig.add_subplot(gs[1, 2])
    type_confs = {}
    for gm in gmaps:
        pt = gm.phrase.phrase_type.value
        if pt not in type_confs:
            type_confs[pt] = []
        type_confs[pt].append(gm.confidence)
    if type_confs:
        types = list(type_confs.keys())
        means = [np.mean(type_confs[t]) for t in types]
        stds = [np.std(type_confs[t]) for t in types]
        bars = ax_type.bar(types, means, yerr=stds, color=["#2ecc71", "#e67e22", "#9b59b6"],
                          edgecolor="white", capsize=5)
    ax_type.set_ylabel("Confidence", fontsize=10)
    ax_type.set_title("Confidence by Type", fontsize=11)

    # ── 5. Temporal profiles overlay ──
    ax_temp = fig.add_subplot(gs[1, 3])
    for gm in gmaps[:6]:
        color = CATEGORY_COLORS[gm.category]
        ax_temp.plot(gm.temporal_profile, label=gm.phrase.text[:20], alpha=0.7, color=color)
    ax_temp.set_xlabel("Frame", fontsize=10)
    ax_temp.set_ylabel("Attention", fontsize=10)
    ax_temp.set_title("Temporal Profiles", fontsize=11)
    ax_temp.legend(fontsize=6, loc="upper right")

    # ── 6. Top-4 phrase spatial heatmaps (bottom row) ──
    sorted_gmaps = sorted(gmaps, key=lambda g: g.confidence, reverse=True)
    for col, gm in enumerate(sorted_gmaps[:4]):
        ax = fig.add_subplot(gs[2, col])
        best_t = int(np.argmax(gm.temporal_profile))
        frame_idx = min(best_t, len(video_frames) - 1)
        smap_idx = min(best_t, len(gm.spatial_maps) - 1)

        frame = video_frames[frame_idx]
        smap = gm.spatial_maps[smap_idx]
        fh, fw = frame.shape[:2]
        smap_up = zoom(smap, (fh / smap.shape[0], fw / smap.shape[1]), order=1)
        smap_up = np.clip(smap_up, 0, 1)

        ax.imshow(frame)
        ax.imshow(smap_up, cmap="jet", alpha=0.5, vmin=0, vmax=1)
        color = CATEGORY_COLORS[gm.category]
        ax.set_title(
            f'"{gm.phrase.text[:25]}"\nc={gm.confidence:.3f}',
            fontsize=9, color=color, fontweight="bold",
        )
        ax.axis("off")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Dashboard saved to: {output_path}")


def visualize_metrics_report(
    metrics_dict: dict,
    output_path: str,
):
    """Save a text-based metrics report."""
    lines = ["=" * 60, "CMGE Evaluation Metrics Report", "=" * 60, ""]

    for key, val in metrics_dict.items():
        if isinstance(val, float):
            lines.append(f"  {key:40s}: {val:.4f}")
        elif isinstance(val, dict):
            lines.append(f"  {key}:")
            for k2, v2 in val.items():
                lines.append(f"    {k2:36s}: {v2:.4f}")
        else:
            lines.append(f"  {key:40s}: {val}")

    lines.append("")
    lines.append("=" * 60)

    report = "\n".join(lines)
    with open(output_path, "w") as f:
        f.write(report)
    print(report)
    print(f"\nReport saved to: {output_path}")
