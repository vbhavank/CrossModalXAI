"""
Grounding Computation Module
=============================
Computes spatiotemporal grounding maps from cross-modal attention.
Each phrase gets: spatial maps per frame, temporal interval, confidence score.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from enum import Enum

from .phrase_extractor import Phrase, PhraseType


class GroundingCategory(Enum):
    WELL_GROUNDED = "well_grounded"
    PARTIALLY_GROUNDED = "partially_grounded"
    MISGROUNDED = "misgrounded"
    UNGROUNDED = "ungrounded"


@dataclass
class GroundingMap:
    """Spatiotemporal grounding map for a single phrase."""
    phrase: Phrase
    # Spatial attention maps: list of 2D arrays, one per sampled frame
    spatial_maps: List[np.ndarray]
    # Temporal attention profile: attention mass per frame
    temporal_profile: np.ndarray
    # Estimated temporal interval [start_frame, end_frame]
    temporal_interval: Tuple[int, int]
    # Grounding confidence score ∈ [0, 1]
    confidence: float
    # Grounding quality category
    category: GroundingCategory = GroundingCategory.UNGROUNDED
    # Peak spatial location per frame: list of (row, col) tuples
    peak_locations: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class CMGEExplanation:
    """Complete CMGE explanation for a video-response pair."""
    video_path: str
    query: str
    response: str
    phrases: List[Phrase]
    grounding_maps: List[GroundingMap]
    response_grounding_score: float  # overall response-level score
    num_frames: int
    frame_indices: List[int]  # which original frames were sampled


class GroundingComputer:
    """Compute spatiotemporal grounding maps from attention matrices."""

    def __init__(self, config):
        self.config = config

    def compute(
        self,
        phrases: List[Phrase],
        cross_attention: np.ndarray,
        visual_grid_shape: Tuple[int, int, int],
        response_token_start: int,
    ) -> List[GroundingMap]:
        """
        Compute grounding maps for all phrases.

        Args:
            phrases: extracted phrases with token_ids
            cross_attention: [response_len, num_visual_tokens]
            visual_grid_shape: (T, H, W) of the visual token grid
            response_token_start: offset of response tokens in full sequence

        Returns:
            List of GroundingMap, one per phrase
        """
        T, H, W = visual_grid_shape
        num_visual = T * H * W
        assert cross_attention.shape[1] >= num_visual, (
            f"Attention has {cross_attention.shape[1]} visual tokens "
            f"but grid expects {num_visual}"
        )

        # Trim to actual visual token count (in case of padding)
        cross_attention = cross_attention[:, :num_visual]

        grounding_maps = []

        for phrase in phrases:
            gmap = self._compute_single(
                phrase, cross_attention, T, H, W, response_token_start
            )
            grounding_maps.append(gmap)

        return grounding_maps

    def _compute_single(
        self,
        phrase: Phrase,
        cross_attention: np.ndarray,
        T: int, H: int, W: int,
        response_token_start: int,
    ) -> GroundingMap:
        """Compute grounding map for a single phrase."""

        # ── Step 1: Phrase-level attention pooling ──
        if phrase.token_ids is None or len(phrase.token_ids) == 0:
            # No token alignment available; use uniform
            phrase_attn = np.ones(cross_attention.shape[1]) / cross_attention.shape[1]
        else:
            # Map global token indices to local response indices
            local_indices = [
                tid - response_token_start
                for tid in phrase.token_ids
                if 0 <= (tid - response_token_start) < cross_attention.shape[0]
            ]

            if not local_indices:
                phrase_attn = np.ones(cross_attention.shape[1]) / cross_attention.shape[1]
            else:
                phrase_rows = cross_attention[local_indices, :]  # [num_tokens, vis_len]

                if self.config.phrase_pool_method == "max":
                    phrase_attn = phrase_rows.max(axis=0)  # [vis_len]
                else:
                    phrase_attn = phrase_rows.mean(axis=0)

        # Normalize
        attn_sum = phrase_attn.sum()
        if attn_sum > 0:
            phrase_attn_norm = phrase_attn / attn_sum
        else:
            phrase_attn_norm = np.ones_like(phrase_attn) / len(phrase_attn)

        # ── Step 2: Reshape to spatial-temporal grid ──
        # Visual tokens are ordered as [t0_h0_w0, t0_h0_w1, ..., t0_hH_wW, t1_h0_w0, ...]
        attn_3d = phrase_attn_norm.reshape(T, H, W)

        # ── Step 3: Compute spatial maps per frame ──
        spatial_maps = []
        peak_locations = []
        for t in range(T):
            smap = attn_3d[t]  # [H, W]
            # Min-max normalize within frame
            smin, smax = smap.min(), smap.max()
            if smax - smin > 1e-10:
                smap_norm = (smap - smin) / (smax - smin)
            else:
                smap_norm = np.zeros_like(smap)
            spatial_maps.append(smap_norm)

            # Peak location
            peak_idx = np.unravel_index(smap.argmax(), smap.shape)
            peak_locations.append(peak_idx)

        # ── Step 4: Compute temporal attention profile ──
        temporal_profile = attn_3d.sum(axis=(1, 2))  # [T]
        # Normalize
        tp_sum = temporal_profile.sum()
        if tp_sum > 0:
            temporal_profile = temporal_profile / tp_sum

        # ── Step 5: Estimate temporal interval ──
        temporal_interval = self._estimate_temporal_interval(
            temporal_profile, self.config.temporal_threshold
        )

        # ── Step 6: Compute grounding confidence ──
        confidence = self._compute_confidence(phrase_attn_norm)

        # ── Step 7: Classify grounding category ──
        category = self._classify_grounding(confidence)

        return GroundingMap(
            phrase=phrase,
            spatial_maps=spatial_maps,
            temporal_profile=temporal_profile,
            temporal_interval=temporal_interval,
            confidence=confidence,
            category=category,
            peak_locations=peak_locations,
        )

    def _estimate_temporal_interval(
        self, temporal_profile: np.ndarray, threshold: float
    ) -> Tuple[int, int]:
        """
        Find the smallest contiguous interval containing at least
        threshold fraction of the temporal attention mass.
        """
        T = len(temporal_profile)
        total_mass = temporal_profile.sum()
        if total_mass < 1e-10:
            return (0, T - 1)

        target_mass = threshold * total_mass
        best_start, best_end = 0, T - 1
        best_length = T

        for start in range(T):
            cumsum = 0.0
            for end in range(start, T):
                cumsum += temporal_profile[end]
                if cumsum >= target_mass:
                    length = end - start + 1
                    if length < best_length:
                        best_length = length
                        best_start = start
                        best_end = end
                    break

        return (best_start, best_end)

    def _compute_confidence(self, attn_distribution: np.ndarray) -> float:
        """
        Compute grounding confidence as 1 - normalized_entropy.
        High confidence = focused attention; low = diffuse.
        """
        # Remove zeros to avoid log(0)
        attn = attn_distribution[attn_distribution > 1e-10]
        if len(attn) == 0:
            return 0.0

        entropy = -np.sum(attn * np.log(attn + 1e-10))
        max_entropy = np.log(len(attn_distribution))

        if max_entropy < 1e-10:
            return 1.0

        normalized_entropy = entropy / max_entropy
        confidence = 1.0 - normalized_entropy
        return float(np.clip(confidence, 0.0, 1.0))

    def _classify_grounding(self, confidence: float) -> GroundingCategory:
        """Classify phrase grounding quality based on confidence."""
        if confidence > self.config.confidence_high:
            return GroundingCategory.WELL_GROUNDED
        elif confidence > self.config.confidence_low:
            return GroundingCategory.PARTIALLY_GROUNDED
        else:
            return GroundingCategory.UNGROUNDED

    def compute_response_score(
        self, grounding_maps: List[GroundingMap]
    ) -> float:
        """
        Compute response-level grounding score as weighted average of
        per-phrase confidence.
        """
        if not grounding_maps:
            return 0.0

        # Semantic importance weights by phrase type
        type_weights = {
            PhraseType.ENTITY: 1.0,
            PhraseType.ACTION: 0.8,
            PhraseType.ATTRIBUTE: 0.5,
        }

        weighted_sum = 0.0
        weight_sum = 0.0

        for gmap in grounding_maps:
            w = type_weights.get(gmap.phrase.phrase_type, 0.5)
            weighted_sum += gmap.confidence * w
            weight_sum += w

        if weight_sum > 0:
            return weighted_sum / weight_sum
        return 0.0
