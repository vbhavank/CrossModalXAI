"""
Attention Extraction Module
============================
Extracts cross-modal attention from Qwen2-VL's decoder layers.
Supports three aggregation strategies: uniform, gradient-weighted, and rollout.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class AttentionResult:
    """Stores extracted and aggregated attention."""
    # Aggregated cross-modal attention: [response_len, num_visual_tokens]
    cross_attention: np.ndarray
    # Per-layer per-head raw attention: {layer_idx: tensor [heads, seq, seq]}
    raw_attentions: Optional[Dict[int, torch.Tensor]] = None
    # Visual token grid shape: (num_temporal, grid_h, grid_w)
    visual_grid_shape: Tuple[int, int, int] = None
    # Index ranges
    visual_token_start: int = 0
    visual_token_end: int = 0
    response_token_start: int = 0
    response_token_end: int = 0


class AttentionExtractor:
    """
    Extract cross-modal attention from Qwen2-VL.

    Works by running a teacher-forcing forward pass with the complete
    input+response sequence and output_attentions=True, then extracting
    the text→visual attention submatrix.
    """

    def __init__(self, model, processor, config):
        self.model = model
        self.processor = processor
        self.config = config
        self.device = next(model.parameters()).device

    def _identify_token_ranges(
        self, input_ids: torch.Tensor
    ) -> Tuple[int, int, int]:
        """
        Identify where visual tokens and response tokens are in the sequence.

        For Qwen2-VL, visual tokens are bounded by special tokens:
        <|vision_start|> ... <|vision_end|>

        Returns: (visual_start, visual_end, input_end)
        """
        ids = input_ids[0].tolist()
        tokenizer = self.processor.tokenizer

        # Find vision token boundaries
        # Qwen2-VL uses image_pad tokens (ID 151655) between vision_start and vision_end
        vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")

        vis_start = None
        vis_end = None
        for i, tid in enumerate(ids):
            if tid == vision_start_id and vis_start is None:
                vis_start = i + 1  # tokens after the start marker
            if tid == vision_end_id and vis_start is not None:
                vis_end = i        # tokens before the end marker
                break

        if vis_start is None or vis_end is None:
            # Fallback: look for the image_pad token ID (151655)
            pad_id = 151655
            pad_positions = [i for i, t in enumerate(ids) if t == pad_id]
            if pad_positions:
                vis_start = pad_positions[0]
                vis_end = pad_positions[-1] + 1
            else:
                raise ValueError(
                    "Could not identify visual tokens in the input sequence. "
                    "Ensure the input contains video/image tokens."
                )

        return vis_start, vis_end

    def extract(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        response_token_ids: Optional[List[int]] = None,
    ) -> AttentionResult:
        """
        Run teacher-forcing forward pass and extract cross-modal attention.

        Args:
            input_ids: complete sequence [1, seq_len] (input + response)
            attention_mask: [1, seq_len]
            pixel_values: visual features from processor
            image_grid_thw / video_grid_thw: spatial-temporal grid dims
            response_token_ids: which tokens are the response (for slicing)

        Returns:
            AttentionResult with aggregated cross-modal attention
        """
        self.model.eval()

        # Identify visual token range
        vis_start, vis_end = self._identify_token_ranges(input_ids)
        num_visual = vis_end - vis_start

        # Determine grid shape from processor info
        grid_thw = video_grid_thw if video_grid_thw is not None else image_grid_thw
        if grid_thw is not None:
            t, h, w = grid_thw[0].tolist()
            t, h, w = int(t), int(h), int(w)
            # Qwen2-VL merges 2×2 spatial patches into one token (merge_size=2)
            h = h // 2
            w = w // 2
        else:
            # Fallback: assume square spatial grid
            t = 1
            spatial = int(np.sqrt(num_visual))
            h = w = spatial

        # Determine response token range
        seq_len = input_ids.shape[1]
        if response_token_ids is not None:
            resp_len = len(response_token_ids)
            resp_start = seq_len - resp_len
            resp_end = seq_len
        else:
            # Assume last 1/3 is response (rough fallback)
            resp_start = seq_len * 2 // 3
            resp_end = seq_len

        # ── Forward pass with attention output ──
        forward_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_attentions": True,
            "return_dict": True,
        }
        if pixel_values is not None:
            forward_kwargs["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            forward_kwargs["image_grid_thw"] = image_grid_thw
        if video_grid_thw is not None:
            forward_kwargs["video_grid_thw"] = video_grid_thw

        if self.config.aggregation_method == "gradient":
            # Need gradients for gradient-weighted aggregation
            forward_kwargs["input_ids"] = input_ids.detach().requires_grad_(False)
            with torch.enable_grad():
                outputs = self.model(**forward_kwargs)
                # Compute gradient of log-prob w.r.t. attention
                logits = outputs.logits[0, resp_start:resp_end]
                target = input_ids[0, resp_start:resp_end]
                log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                selected_log_probs = log_probs.gather(1, target.unsqueeze(1)).sum()

                attentions = outputs.attentions  # tuple of [1, heads, seq, seq]

                # Compute gradient weights per layer
                grad_weights = []
                for layer_attn in attentions:
                    if layer_attn.requires_grad:
                        grad = torch.autograd.grad(
                            selected_log_probs, layer_attn,
                            retain_graph=True, allow_unused=True
                        )[0]
                        if grad is not None:
                            weight = grad.abs().mean().item()
                        else:
                            weight = 1.0
                    else:
                        weight = 1.0
                    grad_weights.append(weight)

                # Normalize weights
                total = sum(grad_weights) + 1e-10
                grad_weights = [w / total for w in grad_weights]
        else:
            with torch.no_grad():
                outputs = self.model(**forward_kwargs)
            attentions = outputs.attentions
            grad_weights = None

        # ── Aggregate attention ──
        num_layers = len(attentions)

        if self.config.layers_to_use == "last_k":
            layer_indices = list(range(
                max(0, num_layers - self.config.last_k_layers), num_layers
            ))
        elif self.config.layers_to_use == "middle":
            mid = num_layers // 2
            k = min(self.config.last_k_layers, num_layers)
            layer_indices = list(range(
                max(0, mid - k // 2), min(num_layers, mid + k // 2)
            ))
        else:
            layer_indices = list(range(num_layers))

        if self.config.aggregation_method == "rollout":
            cross_attn = self._rollout_aggregation(
                attentions, layer_indices, vis_start, vis_end,
                resp_start, resp_end
            )
        elif self.config.aggregation_method == "gradient":
            cross_attn = self._gradient_aggregation(
                attentions, layer_indices, grad_weights,
                vis_start, vis_end, resp_start, resp_end
            )
        else:  # uniform
            cross_attn = self._uniform_aggregation(
                attentions, layer_indices,
                vis_start, vis_end, resp_start, resp_end
            )

        return AttentionResult(
            cross_attention=cross_attn,
            visual_grid_shape=(t, h, w),
            visual_token_start=vis_start,
            visual_token_end=vis_end,
            response_token_start=resp_start,
            response_token_end=resp_end,
        )

    def _uniform_aggregation(
        self, attentions, layer_indices, vis_start, vis_end, resp_start, resp_end
    ) -> np.ndarray:
        """Average attention across all selected layers and heads."""
        aggregated = None
        count = 0

        for li in layer_indices:
            attn = attentions[li][0].float()  # [heads, seq, seq]
            # Extract: response_tokens attending to visual_tokens
            cross = attn[:, resp_start:resp_end, vis_start:vis_end]  # [heads, resp_len, vis_len]
            cross_avg = cross.mean(dim=0)  # [resp_len, vis_len]

            if aggregated is None:
                aggregated = cross_avg
            else:
                aggregated = aggregated + cross_avg
            count += 1

        aggregated = aggregated / count
        return aggregated.cpu().numpy()

    def _gradient_aggregation(
        self, attentions, layer_indices, grad_weights,
        vis_start, vis_end, resp_start, resp_end
    ) -> np.ndarray:
        """Gradient-weighted attention aggregation."""
        aggregated = None

        for li in layer_indices:
            attn = attentions[li][0].detach().float()  # [heads, seq, seq]
            cross = attn[:, resp_start:resp_end, vis_start:vis_end]
            cross_avg = cross.mean(dim=0)  # [resp_len, vis_len]

            weight = grad_weights[li] if grad_weights else 1.0 / len(layer_indices)
            weighted = cross_avg * weight

            if aggregated is None:
                aggregated = weighted
            else:
                aggregated = aggregated + weighted
            count = 1  # weights already normalized

        return aggregated.cpu().numpy()

    def _rollout_aggregation(
        self, attentions, layer_indices, vis_start, vis_end, resp_start, resp_end
    ) -> np.ndarray:
        """
        Attention rollout: multiply attention matrices across layers,
        accounting for residual connections.
        """
        rollout = None

        for li in layer_indices:
            attn = attentions[li][0].float()  # [heads, seq, seq]
            # Average across heads
            attn_avg = attn.mean(dim=0)  # [seq, seq]
            # Add residual: A_hat = 0.5 * I + 0.5 * A
            seq_len = attn_avg.shape[0]
            identity = torch.eye(seq_len, device=attn_avg.device)
            attn_res = 0.5 * identity + 0.5 * attn_avg
            # Normalize rows
            attn_res = attn_res / (attn_res.sum(dim=-1, keepdim=True) + 1e-10)

            if rollout is None:
                rollout = attn_res
            else:
                rollout = torch.matmul(rollout, attn_res)

        # Extract cross-modal submatrix
        cross = rollout[resp_start:resp_end, vis_start:vis_end]
        return cross.cpu().numpy()
