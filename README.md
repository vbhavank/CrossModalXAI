"""
Evaluation Metrics Module
=========================
Implements all CMGE evaluation metrics:
  - Faithfulness (perturbation-based, insertion/deletion curves)
  - Spatial grounding accuracy (pointing, IoU, weighted recall)
  - Temporal grounding accuracy (tIoU, attention mass recall)
  - Grounding confidence statistics
  - Hallucination detection (AUROC of confidence scores)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .grounding import GroundingMap, GroundingCategory, CMGEExplanation
from .phrase_extractor import PhraseType


@dataclass
class GroundingMetrics:
    """Container for all computed metrics."""
    # Response-level
    response_grounding_score: float = 0.0
    num_phrases: int = 0

    # Per-category counts
    num_well_grounded: int = 0
    num_partially_grounded: int = 0
    num_misgrounded: int = 0
    num_ungrounded: int = 0

    # Confidence statistics
    mean_confidence: float = 0.0
    median_confidence: float = 0.0
    std_confidence: float = 0.0
    confidence_per_type: Dict[str, float] = None

    # Faithfulness (perturbation-based)
    faithfulness_score: float = 0.0       # confidence drop when masking attended regions
    random_mask_score: float = 0.0        # confidence drop for random masking (baseline)
    faithfulness_ratio: float = 0.0       # ratio of informed vs random drop

    # Insertion / deletion AUC
    insertion_auc: float = 0.0
    deletion_auc: float = 0.0

    # Spatial metrics (only if ground truth provided)
    pointing_accuracy: float = -1.0
    spatial_iou: float = -1.0
    weighted_spatial_recall: float = -1.0

    # Temporal metrics (only if ground truth provided)
    temporal_iou: float = -1.0
    temporal_attn_recall: float = -1.0

    # Hallucination (only if labels provided)
    hallucination_auroc: float = -1.0


def compute_grounding_statistics(
    explanation: CMGEExplanation,
) -> GroundingMetrics:
    """Compute basic grounding statistics from an explanation."""
    metrics = GroundingMetrics()
    gmaps = explanation.grounding_maps
    metrics.num_phrases = len(gmaps)
    metrics.response_grounding_score = explanation.response_grounding_score

    # Category counts
    for gm in gmaps:
        if gm.category == GroundingCategory.WELL_GROUNDED:
            metrics.num_well_grounded += 1
        elif gm.category == GroundingCategory.PARTIALLY_GROUNDED:
            metrics.num_partially_grounded += 1
        elif gm.category == GroundingCategory.MISGROUNDED:
            metrics.num_misgrounded += 1
        else:
            metrics.num_ungrounded += 1

    # Confidence stats
    confidences = [gm.confidence for gm in gmaps]
    if confidences:
        metrics.mean_confidence = float(np.mean(confidences))
        metrics.median_confidence = float(np.median(confidences))
        metrics.std_confidence = float(np.std(confidences))

    # Per phrase-type confidence
    type_confs = {}
    for gm in gmaps:
        ptype = gm.phrase.phrase_type.value
        if ptype not in type_confs:
            type_confs[ptype] = []
        type_confs[ptype].append(gm.confidence)
    metrics.confidence_per_type = {
        k: float(np.mean(v)) for k, v in type_confs.items()
    }

    return metrics


def compute_faithfulness(
    model,
    processor,
    input_ids,
    attention_mask,
    pixel_values,
    video_grid_thw,
    image_grid_thw,
    explanation: CMGEExplanation,
    config,
) -> Tuple[float, float, float]:
    """
    Perturbation-based faithfulness evaluation.

    For each phrase, mask the top-attended visual tokens and measure the
    drop in model confidence for the corresponding output tokens.
    Compare against random masking.

    Returns: (informed_drop, random_drop, faithfulness_ratio)
    """
    import torch

    device = next(model.parameters()).device
    model.eval()

    # Get baseline confidence (no masking)
    with torch.no_grad():
        base_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "return_dict": True,
        }
        if pixel_values is not None:
            base_kwargs["pixel_values"] = pixel_values
        if video_grid_thw is not None:
            base_kwargs["video_grid_thw"] = video_grid_thw
        if image_grid_thw is not None:
            base_kwargs["image_grid_thw"] = image_grid_thw

        base_outputs = model(**base_kwargs)
        base_logits = base_outputs.logits[0]  # [seq_len, vocab]

    # Compute baseline log-probs for response tokens
    resp_start = explanation.grounding_maps[0].phrase.token_ids[0] if explanation.grounding_maps else 0
    resp_end = input_ids.shape[1]

    base_log_probs = torch.nn.functional.log_softmax(base_logits, dim=-1)
    target_ids = input_ids[0, resp_start:resp_end]
    base_confidence = base_log_probs[resp_start - 1:resp_end - 1].gather(
        1, target_ids.unsqueeze(1)
    ).mean().item()

    # ── Informed masking: mask top-attended visual tokens ──
    # Aggregate attention across all phrases to find globally important tokens
    all_attns = []
    for gmap in explanation.grounding_maps:
        if gmap.phrase.token_ids:
            all_attns.append(
                np.concatenate([sm.flatten() for sm in gmap.spatial_maps])
            )
    if all_attns:
        # Pool across phrases
        max_len = max(a.shape[0] for a in all_attns)
        padded = np.zeros((len(all_attns), max_len))
        for i, a in enumerate(all_attns):
            padded[i, :a.shape[0]] = a
        global_attn = padded.max(axis=0)
    else:
        global_attn = np.ones(100)

    # Find top-k% tokens to mask
    num_to_mask = max(1, int(len(global_attn) * config.faithfulness_mask_ratio))
    top_indices = np.argsort(global_attn)[-num_to_mask:]

    # Create masked attention_mask (zero out attended visual positions)
    masked_attn_mask = attention_mask.clone()
    grid_thw = video_grid_thw if video_grid_thw is not None else image_grid_thw
    vis_start_approx = 0
    if grid_thw is not None:
        # Find where visual tokens start
        ids_list = input_ids[0].tolist()
        tokenizer = processor.tokenizer
        pad_id = 151655  # image_pad token for Qwen2-VL
        pad_positions = [i for i, t in enumerate(ids_list) if t == pad_id]
        if pad_positions:
            vis_start_approx = pad_positions[0]

    for idx in top_indices:
        abs_idx = vis_start_approx + int(idx)
        if abs_idx < masked_attn_mask.shape[1]:
            masked_attn_mask[0, abs_idx] = 0

    # Forward with masked attention
    with torch.no_grad():
        masked_kwargs = dict(base_kwargs)
        masked_kwargs["attention_mask"] = masked_attn_mask
        masked_outputs = model(**masked_kwargs)
        masked_logits = masked_outputs.logits[0]

    masked_log_probs = torch.nn.functional.log_softmax(masked_logits, dim=-1)
    masked_confidence = masked_log_probs[resp_start - 1:resp_end - 1].gather(
        1, target_ids.unsqueeze(1)
    ).mean().item()

    informed_drop = base_confidence - masked_confidence

    # ── Random masking baseline ──
    random_drops = []
    for _ in range(config.num_perturbation_samples):
        rand_mask = attention_mask.clone()
        rand_indices = np.random.choice(
            len(global_attn), size=num_to_mask, replace=False
        )
        for idx in rand_indices:
            abs_idx = vis_start_approx + int(idx)
            if abs_idx < rand_mask.shape[1]:
                rand_mask[0, abs_idx] = 0

        with torch.no_grad():
            rand_kwargs = dict(base_kwargs)
            rand_kwargs["attention_mask"] = rand_mask
            rand_outputs = model(**rand_kwargs)
            rand_logits = rand_outputs.logits[0]

        rand_log_probs = torch.nn.functional.log_softmax(rand_logits, dim=-1)
        rand_conf = rand_log_probs[resp_start - 1:resp_end - 1].gather(
            1, target_ids.unsqueeze(1)
        ).mean().item()
        random_drops.append(base_confidence - rand_conf)

    random_drop = float(np.mean(random_drops)) if random_drops else 0.0
    faithfulness_ratio = informed_drop / (random_drop + 1e-10)

    return informed_drop, random_drop, faithfulness_ratio


def compute_insertion_deletion_auc(
    model,
    processor,
    input_ids,
    attention_mask,
    pixel_values,
    video_grid_thw,
    image_grid_thw,
    global_attention_ranking: np.ndarray,
    vis_start: int,
    resp_start: int,
    num_steps: int = 10,
) -> Tuple[float, float]:
    """
    Compute insertion and deletion AUC curves.

    Insertion: progressively reveal visual tokens from most to least attended.
    Deletion: progressively remove visual tokens from most to least attended.

    Returns: (insertion_auc, deletion_auc)
    """
    import torch

    device = next(model.parameters()).device
    model.eval()

    num_vis = len(global_attention_ranking)
    sorted_indices = np.argsort(global_attention_ranking)[::-1]  # most attended first
    step_size = max(1, num_vis // num_steps)

    target_ids = input_ids[0, resp_start:]

    def _get_confidence(attn_mask):
        with torch.no_grad():
            fwd_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "return_dict": True,
            }
            if pixel_values is not None:
                fwd_kwargs["pixel_values"] = pixel_values
            if video_grid_thw is not None:
                fwd_kwargs["video_grid_thw"] = video_grid_thw
            if image_grid_thw is not None:
                fwd_kwargs["image_grid_thw"] = image_grid_thw
            out = model(**fwd_kwargs)
            lp = torch.nn.functional.log_softmax(out.logits[0], dim=-1)
            conf = lp[resp_start - 1:-1].gather(1, target_ids.unsqueeze(1)).mean().item()
        return conf

    # ── Insertion: start with all visual tokens masked, reveal top-attended ──
    insertion_scores = []
    ins_mask = attention_mask.clone()
    # Mask all visual tokens
    for i in range(num_vis):
        abs_idx = vis_start + i
        if abs_idx < ins_mask.shape[1]:
            ins_mask[0, abs_idx] = 0
    insertion_scores.append(_get_confidence(ins_mask))

    revealed = 0
    for step in range(num_steps):
        end_idx = min(revealed + step_size, num_vis)
        for i in range(revealed, end_idx):
            abs_idx = vis_start + int(sorted_indices[i])
            if abs_idx < ins_mask.shape[1]:
                ins_mask[0, abs_idx] = 1
        revealed = end_idx
        insertion_scores.append(_get_confidence(ins_mask))

    # ── Deletion: start with all visible, remove top-attended ──
    deletion_scores = []
    del_mask = attention_mask.clone()
    deletion_scores.append(_get_confidence(del_mask))

    removed = 0
    for step in range(num_steps):
        end_idx = min(removed + step_size, num_vis)
        for i in range(removed, end_idx):
            abs_idx = vis_start + int(sorted_indices[i])
            if abs_idx < del_mask.shape[1]:
                del_mask[0, abs_idx] = 0
        removed = end_idx
        deletion_scores.append(_get_confidence(del_mask))

    # Compute AUC using trapezoidal rule
    x = np.linspace(0, 1, len(insertion_scores))
    insertion_auc = float(np.trapz(insertion_scores, x))
    deletion_auc = float(np.trapz(deletion_scores, x))

    return insertion_auc, deletion_auc


def compute_spatial_metrics(
    grounding_map: GroundingMap,
    gt_bbox: Tuple[int, int, int, int],  # (x1, y1, x2, y2) normalized [0,1]
    gt_frame_idx: int,
    frame_height: int,
    frame_width: int,
) -> Dict[str, float]:
    """
    Compute spatial grounding metrics against a ground-truth bounding box.

    Args:
        grounding_map: the phrase's grounding map
        gt_bbox: ground-truth box (x1, y1, x2, y2) in [0,1] normalized coords
        gt_frame_idx: which frame the GT box refers to (index into spatial_maps)
        frame_height, frame_width: original frame dimensions

    Returns:
        dict with pointing_accuracy, spatial_iou, weighted_spatial_recall
    """
    from scipy.ndimage import zoom

    if gt_frame_idx >= len(grounding_map.spatial_maps):
        return {"pointing_accuracy": 0.0, "spatial_iou": 0.0, "weighted_spatial_recall": 0.0}

    smap = grounding_map.spatial_maps[gt_frame_idx]  # [H', W']
    grid_h, grid_w = smap.shape

    # Upscale spatial map to original resolution
    scale_h = frame_height / grid_h
    scale_w = frame_width / grid_w
    smap_full = zoom(smap, (scale_h, scale_w), order=1)

    # Create GT mask
    x1, y1, x2, y2 = gt_bbox
    x1_px = int(x1 * frame_width)
    y1_px = int(y1 * frame_height)
    x2_px = int(x2 * frame_width)
    y2_px = int(y2 * frame_height)
    gt_mask = np.zeros((frame_height, frame_width), dtype=bool)
    gt_mask[y1_px:y2_px, x1_px:x2_px] = True

    # ── Pointing accuracy ──
    peak = np.unravel_index(smap_full.argmax(), smap_full.shape)
    pointing = 1.0 if gt_mask[peak[0], peak[1]] else 0.0

    # ── Spatial IoU ──
    thresh = 0.5
    pred_mask = smap_full >= thresh
    intersection = (pred_mask & gt_mask).sum()
    union = (pred_mask | gt_mask).sum()
    iou = float(intersection) / float(union + 1e-10)

    # ── Weighted spatial recall ──
    total_attn = smap_full.sum()
    if total_attn > 0:
        wsr = float(smap_full[gt_mask].sum()) / total_attn
    else:
        wsr = 0.0

    return {
        "pointing_accuracy": pointing,
        "spatial_iou": iou,
        "weighted_spatial_recall": wsr,
    }


def compute_temporal_metrics(
    grounding_map: GroundingMap,
    gt_interval: Tuple[int, int],  # (start_frame, end_frame)
) -> Dict[str, float]:
    """
    Compute temporal grounding metrics against a ground-truth interval.

    Returns:
        dict with temporal_iou and temporal_attention_recall
    """
    pred_start, pred_end = grounding_map.temporal_interval
    gt_start, gt_end = gt_interval

    # ── Temporal IoU ──
    intersection_start = max(pred_start, gt_start)
    intersection_end = min(pred_end, gt_end)
    intersection = max(0, intersection_end - intersection_start + 1)

    union = (pred_end - pred_start + 1) + (gt_end - gt_start + 1) - intersection
    tiou = float(intersection) / float(union + 1e-10)

    # ── Temporal attention mass recall ──
    tp = grounding_map.temporal_profile
    total_mass = tp.sum()
    if total_mass > 0 and gt_start < len(tp) and gt_end < len(tp):
        gt_mass = tp[gt_start:gt_end + 1].sum()
        attn_recall = float(gt_mass) / float(total_mass)
    else:
        attn_recall = 0.0

    return {
        "temporal_iou": tiou,
        "temporal_attention_recall": attn_recall,
    }


def compute_hallucination_auroc(
    confidences: List[float],
    labels: List[int],  # 1 = hallucinated, 0 = factual
) -> float:
    """
    Compute AUROC for hallucination detection using confidence as predictor.
    Low confidence → more likely hallucinated.

    Args:
        confidences: per-phrase grounding confidence scores
        labels: binary hallucination labels

    Returns:
        AUROC score
    """
    from sklearn.metrics import roc_auc_score

    # Invert confidence: higher "score" should mean more hallucinated
    scores = [1.0 - c for c in confidences]
    try:
        return roc_auc_score(labels, scores)
    except ValueError:
        return 0.5  # undefined if only one class


def aggregate_metrics_over_dataset(
    all_metrics: List[GroundingMetrics],
) -> Dict[str, float]:
    """Aggregate metrics across a dataset of explanations."""
    summary = {}

    if not all_metrics:
        return summary

    # Average grounding score
    summary["mean_response_grounding_score"] = np.mean(
        [m.response_grounding_score for m in all_metrics]
    )
    summary["mean_confidence"] = np.mean([m.mean_confidence for m in all_metrics])
    summary["mean_faithfulness_score"] = np.mean(
        [m.faithfulness_score for m in all_metrics if m.faithfulness_score > 0]
    ) if any(m.faithfulness_score > 0 for m in all_metrics) else 0.0

    # Category distribution
    total_phrases = sum(m.num_phrases for m in all_metrics)
    if total_phrases > 0:
        summary["frac_well_grounded"] = sum(
            m.num_well_grounded for m in all_metrics
        ) / total_phrases
        summary["frac_partially_grounded"] = sum(
            m.num_partially_grounded for m in all_metrics
        ) / total_phrases
        summary["frac_ungrounded"] = sum(
            m.num_ungrounded for m in all_metrics
        ) / total_phrases

    # Spatial/temporal (if available)
    spa_vals = [m.spatial_iou for m in all_metrics if m.spatial_iou >= 0]
    if spa_vals:
        summary["mean_spatial_iou"] = np.mean(spa_vals)
    tmp_vals = [m.temporal_iou for m in all_metrics if m.temporal_iou >= 0]
    if tmp_vals:
        summary["mean_temporal_iou"] = np.mean(tmp_vals)

    return summary
