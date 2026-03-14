"""
CMGE Configuration
==================
Central configuration for the Cross-Modal Grounding Explanations framework.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CMGEConfig:
    # ── Model ──
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct"
    device: str = "cuda"
    torch_dtype: str = "bfloat16"          # "float16", "bfloat16", "float32"
    max_new_tokens: int = 256

    # ── Video processing ──
    max_frames: int = 32                    # max frames sampled from video
    frame_rate: float = 1.0                 # frames per second for sampling
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 1280 * 28 * 28

    # ── Attention aggregation ──
    aggregation_method: str = "gradient"    # "uniform", "gradient", "rollout"
    layers_to_use: str = "all"             # "all", "last_k", "middle"
    last_k_layers: int = 8                  # used when layers_to_use == "last_k"

    # ── Phrase extraction ──
    phrase_method: str = "spacy"            # "spacy" or "rule_based"
    spacy_model: str = "en_core_web_sm"

    # ── Grounding computation ──
    temporal_threshold: float = 0.75        # θ_τ: fraction of attention mass for temporal interval
    spatial_binarize_thresh: float = 0.5    # threshold for binary spatial map (for IoU)
    phrase_pool_method: str = "max"         # "max" or "mean"

    # ── Grounding quality thresholds ──
    confidence_high: float = 0.4            # above → well-grounded
    confidence_low: float = 0.15            # below → ungrounded/hallucinated

    # ── Faithfulness evaluation ──
    faithfulness_mask_ratio: float = 0.3    # fraction of top-attended tokens to mask
    num_perturbation_samples: int = 5       # number of random mask samples for comparison

    # ── Visualization ──
    colormap: str = "jet"
    overlay_alpha: float = 0.5
    output_dir: str = "./cmge_outputs"
