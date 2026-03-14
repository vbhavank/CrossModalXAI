"""
CMGE Pipeline
=============
Orchestrates the full Cross-Modal Grounding Explanation workflow:
  1. Load model and video
  2. Generate VLM response
  3. Extract phrases
  4. Extract cross-modal attention
  5. Compute spatiotemporal grounding maps
  6. Evaluate metrics
  7. Visualize
"""

import os
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple

from .config import CMGEConfig
from .phrase_extractor import SpaCyPhraseExtractor, align_phrases_to_tokens, Phrase
from .attention_extractor import AttentionExtractor, AttentionResult
from .grounding import GroundingComputer, GroundingMap, CMGEExplanation
from .metrics import (
    compute_grounding_statistics,
    compute_faithfulness,
    compute_insertion_deletion_auc,
    GroundingMetrics,
)
from .visualization import (
    extract_video_frames,
    visualize_phrase_grounding,
    visualize_summary_dashboard,
    visualize_metrics_report,
)


class CMGEPipeline:
    """End-to-end CMGE explanation pipeline."""

    def __init__(self, config: Optional[CMGEConfig] = None):
        self.config = config or CMGEConfig()
        self.model = None
        self.processor = None
        self.phrase_extractor = None
        self.attention_extractor = None
        self.grounding_computer = None
        self._loaded = False

    def load(self):
        """Load model, processor, and NLP tools."""
        print(f"Loading model: {self.config.model_name}")
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.config.torch_dtype, torch.bfloat16)

        # Load with eager attention to enable attention weight extraction
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.config.model_name,
            torch_dtype=torch_dtype,
            device_map="auto",
            attn_implementation="eager",  # CRITICAL: needed for attention extraction
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            min_pixels=self.config.min_pixels,
            max_pixels=self.config.max_pixels,
        )

        print("Loading phrase extractor...")
        self.phrase_extractor = SpaCyPhraseExtractor(self.config.spacy_model)

        self.attention_extractor = AttentionExtractor(
            self.model, self.processor, self.config
        )
        self.grounding_computer = GroundingComputer(self.config)

        self._loaded = True
        print("CMGE Pipeline loaded successfully.")

    def explain(
        self,
        video_path: str,
        query: str,
        response_override: Optional[str] = None,
    ) -> CMGEExplanation:
        """
        Generate a full CMGE explanation for a video + query.

        Args:
            video_path: path to the video file
            query: the text query / question
            response_override: if provided, skip generation and explain this response

        Returns:
            CMGEExplanation with all grounding maps
        """
        if not self._loaded:
            self.load()

        device = next(self.model.parameters()).device

        # ── 1. Extract video frames for visualization ──
        print("Extracting video frames...")
        video_frames, frame_indices = extract_video_frames(
            video_path, max_frames=self.config.max_frames
        )
        print(f"  Extracted {len(video_frames)} frames")

        # ── 2. Prepare model inputs ──
        print("Preparing model inputs...")
        from qwen_vl_utils import process_vision_info

        messages = [{
            "role": "user",
            "content": [
                {"type": "video", "video": video_path,
                 "max_pixels": self.config.max_pixels,
                 "min_pixels": self.config.min_pixels},
                {"type": "text", "text": query},
            ],
        }]

        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        # ── 3. Generate response (or use override) ──
        if response_override:
            response_text = response_override
            print(f"  Using provided response: '{response_text[:80]}...'")
        else:
            print("Generating VLM response...")
            with torch.no_grad():
                gen_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=False,
                )
            # Decode only the generated part
            input_len = inputs["input_ids"].shape[1]
            response_ids = gen_ids[0, input_len:]
            response_text = self.processor.tokenizer.decode(
                response_ids, skip_special_tokens=True
            )
            print(f"  Response: '{response_text[:100]}...'")

        # ── 4. Extract phrases ──
        print("Extracting phrases...")
        phrases = self.phrase_extractor.extract(response_text)
        print(f"  Found {len(phrases)} phrases:")
        for ph in phrases:
            print(f"    [{ph.phrase_type.value:10s}] '{ph.text}'")

        # ── 5. Build teacher-forcing input (input + response) ──
        print("Building teacher-forcing sequence...")
        response_token_ids = self.processor.tokenizer.encode(
            response_text, add_special_tokens=False
        )

        # Concatenate input_ids with response tokens
        resp_tensor = torch.tensor(
            [response_token_ids], device=device, dtype=inputs["input_ids"].dtype
        )
        full_input_ids = torch.cat([inputs["input_ids"], resp_tensor], dim=1)
        full_attn_mask = torch.cat([
            inputs["attention_mask"],
            torch.ones_like(resp_tensor),
        ], dim=1)

        response_start_idx = inputs["input_ids"].shape[1]

        # Align phrases to token indices
        phrases = align_phrases_to_tokens(
            phrases, response_text,
            self.processor.tokenizer,
            response_token_ids,
            response_start_idx,
        )

        # ── 6. Extract cross-modal attention ──
        print(f"Extracting attention ({self.config.aggregation_method} aggregation)...")
        attn_result = self.attention_extractor.extract(
            input_ids=full_input_ids,
            attention_mask=full_attn_mask,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            response_token_ids=response_token_ids,
        )
        print(f"  Attention shape: {attn_result.cross_attention.shape}")
        print(f"  Visual grid: {attn_result.visual_grid_shape}")

        # ── 7. Compute grounding maps ──
        print("Computing grounding maps...")
        grounding_maps = self.grounding_computer.compute(
            phrases=phrases,
            cross_attention=attn_result.cross_attention,
            visual_grid_shape=attn_result.visual_grid_shape,
            response_token_start=response_start_idx,
        )

        # ── 8. Compute response-level score ──
        response_score = self.grounding_computer.compute_response_score(grounding_maps)

        explanation = CMGEExplanation(
            video_path=video_path,
            query=query,
            response=response_text,
            phrases=phrases,
            grounding_maps=grounding_maps,
            response_grounding_score=response_score,
            num_frames=len(video_frames),
            frame_indices=frame_indices,
        )

        print(f"\nResponse Grounding Score: {response_score:.4f}")
        for gm in grounding_maps:
            print(f"  [{gm.category.value:20s}] conf={gm.confidence:.3f} "
                  f"t=[{gm.temporal_interval[0]},{gm.temporal_interval[1]}] "
                  f'"{gm.phrase.text}"')

        return explanation

    def evaluate(
        self,
        explanation: CMGEExplanation,
        run_faithfulness: bool = True,
    ) -> GroundingMetrics:
        """
        Compute all evaluation metrics for an explanation.

        Args:
            explanation: the CMGE explanation to evaluate
            run_faithfulness: whether to run perturbation-based faithfulness
                             (requires additional forward passes)

        Returns:
            GroundingMetrics with all computed metrics
        """
        if not self._loaded:
            self.load()

        print("\nComputing evaluation metrics...")
        device = next(self.model.parameters()).device

        # Basic statistics
        metrics = compute_grounding_statistics(explanation)
        print(f"  Response grounding score: {metrics.response_grounding_score:.4f}")
        print(f"  Mean confidence: {metrics.mean_confidence:.4f}")
        print(f"  Categories: WG={metrics.num_well_grounded} PG={metrics.num_partially_grounded} "
              f"UG={metrics.num_ungrounded}")

        # Faithfulness evaluation
        if run_faithfulness:
            print("  Running faithfulness evaluation...")
            from qwen_vl_utils import process_vision_info

            messages = [{
                "role": "user",
                "content": [
                    {"type": "video", "video": explanation.video_path,
                     "max_pixels": self.config.max_pixels,
                     "min_pixels": self.config.min_pixels},
                    {"type": "text", "text": explanation.query},
                ],
            }]
            text_input = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text_input], images=image_inputs,
                videos=video_inputs, padding=True, return_tensors="pt",
            ).to(device)

            # Build full sequence
            response_token_ids = self.processor.tokenizer.encode(
                explanation.response, add_special_tokens=False
            )
            resp_tensor = torch.tensor(
                [response_token_ids], device=device, dtype=inputs["input_ids"].dtype
            )
            full_ids = torch.cat([inputs["input_ids"], resp_tensor], dim=1)
            full_mask = torch.cat([
                inputs["attention_mask"], torch.ones_like(resp_tensor)
            ], dim=1)
            resp_start = inputs["input_ids"].shape[1]

            # Faithfulness via perturbation
            informed_drop, random_drop, ratio = compute_faithfulness(
                self.model, self.processor,
                full_ids, full_mask,
                inputs.get("pixel_values"),
                inputs.get("video_grid_thw"),
                inputs.get("image_grid_thw"),
                explanation, self.config,
            )
            metrics.faithfulness_score = informed_drop
            metrics.random_mask_score = random_drop
            metrics.faithfulness_ratio = ratio
            print(f"  Faithfulness: informed_drop={informed_drop:.4f}, "
                  f"random_drop={random_drop:.4f}, ratio={ratio:.2f}")

            # Insertion/deletion AUC
            print("  Computing insertion/deletion AUC...")
            global_attn = np.zeros(explanation.grounding_maps[0].temporal_profile.shape[0] *
                                   explanation.grounding_maps[0].spatial_maps[0].size)
            for gm in explanation.grounding_maps:
                flat = np.concatenate([sm.flatten() for sm in gm.spatial_maps])
                if flat.shape[0] == global_attn.shape[0]:
                    global_attn = np.maximum(global_attn, flat)

            # Find visual token start
            ids_list = full_ids[0].tolist()
            pad_id = 151655
            pad_positions = [i for i, t in enumerate(ids_list) if t == pad_id]
            vis_start = pad_positions[0] if pad_positions else 0

            ins_auc, del_auc = compute_insertion_deletion_auc(
                self.model, self.processor,
                full_ids, full_mask,
                inputs.get("pixel_values"),
                inputs.get("video_grid_thw"),
                inputs.get("image_grid_thw"),
                global_attn, vis_start, resp_start,
                num_steps=8,
            )
            metrics.insertion_auc = ins_auc
            metrics.deletion_auc = del_auc
            print(f"  Insertion AUC: {ins_auc:.4f}, Deletion AUC: {del_auc:.4f}")

        return metrics

    def visualize(
        self,
        explanation: CMGEExplanation,
        output_dir: Optional[str] = None,
    ):
        """Produce all visualizations for an explanation."""
        output_dir = output_dir or self.config.output_dir
        os.makedirs(output_dir, exist_ok=True)

        print(f"\nGenerating visualizations in: {output_dir}")

        # Extract frames for vis
        video_frames, _ = extract_video_frames(
            explanation.video_path, max_frames=self.config.max_frames
        )

        # Per-phrase visualizations
        visualize_phrase_grounding(
            explanation, video_frames, output_dir,
            colormap=self.config.colormap, alpha=self.config.overlay_alpha,
        )

        # Summary dashboard
        visualize_summary_dashboard(
            explanation, video_frames,
            os.path.join(output_dir, "dashboard.png"),
        )

        print(f"Visualizations complete. Check: {output_dir}")

    def run_full(
        self,
        video_path: str,
        query: str,
        output_dir: Optional[str] = None,
        response_override: Optional[str] = None,
        run_faithfulness: bool = True,
    ) -> Tuple[CMGEExplanation, GroundingMetrics]:
        """
        Run the full CMGE pipeline: explain → evaluate → visualize.

        Returns: (explanation, metrics)
        """
        output_dir = output_dir or self.config.output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Explain
        explanation = self.explain(video_path, query, response_override)

        # Evaluate
        metrics = self.evaluate(explanation, run_faithfulness=run_faithfulness)

        # Visualize
        self.visualize(explanation, output_dir)

        # Save metrics report
        metrics_dict = {
            "response_grounding_score": metrics.response_grounding_score,
            "num_phrases": metrics.num_phrases,
            "mean_confidence": metrics.mean_confidence,
            "median_confidence": metrics.median_confidence,
            "std_confidence": metrics.std_confidence,
            "confidence_per_type": metrics.confidence_per_type or {},
            "category_distribution": {
                "well_grounded": metrics.num_well_grounded,
                "partially_grounded": metrics.num_partially_grounded,
                "misgrounded": metrics.num_misgrounded,
                "ungrounded": metrics.num_ungrounded,
            },
            "faithfulness_score": metrics.faithfulness_score,
            "random_mask_score": metrics.random_mask_score,
            "faithfulness_ratio": metrics.faithfulness_ratio,
            "insertion_auc": metrics.insertion_auc,
            "deletion_auc": metrics.deletion_auc,
        }
        visualize_metrics_report(
            metrics_dict, os.path.join(output_dir, "metrics_report.txt")
        )

        return explanation, metrics
