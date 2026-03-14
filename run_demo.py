"""
CMGE — Cross-Modal Grounding Explanations for Video-Language Models
====================================================================
A post-hoc explanation framework that produces spatiotemporal grounding maps
for each phrase in a VLM's response, enabling fine-grained diagnosis of
visual grounding quality and hallucination detection.

Usage:
    # Run with a synthetic test video (no downloads needed)
    python run_demo.py --use-sample

    # Run on your own video
    python run_demo.py --video path/to/video.mp4 --query "What is happening?"

    # Compare all aggregation methods
    python run_demo.py --video path/to/video.mp4 --query "..." --compare-aggregations
"""

import argparse
import os
import sys
import numpy as np


# ── Synthetic test video generator ──────────────────────────────────────────

def create_sample_video(
    output_path: str,
    duration: float = 3.0,
    fps: int = 24,
    width: int = 320,
    height: int = 240,
) -> str:
    """Create a minimal synthetic video for testing (blue rect collides with red circle)."""
    try:
        import cv2
    except ImportError:
        raise ImportError("OpenCV required: pip install opencv-python")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = int(duration * fps)
    for f in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        t = f / total_frames

        # Animate a blue rectangle moving right
        rect_x = int(t * width * 0.6)
        cv2.rectangle(
            frame,
            (rect_x, height // 3),
            (rect_x + 60, 2 * height // 3),
            (255, 80, 80),
            -1,
        )

        # Animate a red circle moving left
        circle_x = int(width * 0.8 - t * width * 0.3)
        cv2.circle(frame, (circle_x, height // 2), 30, (80, 80, 255), -1)

        writer.write(frame)

    writer.release()
    return output_path


# ── Single explanation runner ────────────────────────────────────────────────

def run_single_explanation(args):
    """Run a full CMGE explanation for a single video + query pair."""
    from cmge import CMGEPipeline, CMGEConfig

    config = CMGEConfig(
        model_name=args.model,
        max_new_tokens=args.max_new_tokens,
        aggregation_method=args.aggregation,
        max_frames=args.max_frames,
        output_dir=args.output_dir,
    )
    if args.dtype:
        config.torch_dtype = args.dtype

    pipeline = CMGEPipeline(config)
    response_override = getattr(args, "response", None)

    print(f"\n{'='*60}")
    print(f"Video  : {args.video}")
    print(f"Query  : {args.query}")
    if response_override:
        print(f"Response (override): {response_override[:80]}")
    print(f"Method : {args.aggregation}")
    print(f"Output : {args.output_dir}")
    print(f"{'='*60}\n")

    explanation, metrics = pipeline.run_full(
        video_path=args.video,
        query=args.query,
        output_dir=args.output_dir,
        response_override=response_override,
        run_faithfulness=not args.skip_faithfulness,
    )

    print("\nDone. Summary:")
    print(f"  Response grounding score : {metrics.response_grounding_score:.4f}")
    print(f"  Mean confidence          : {metrics.mean_confidence:.4f}")
    print(f"  Well-grounded phrases    : {metrics.num_well_grounded}")
    print(f"  Partially grounded       : {metrics.num_partially_grounded}")
    print(f"  Ungrounded               : {metrics.num_ungrounded}")
    if metrics.faithfulness_score is not None:
        print(f"  Faithfulness score       : {metrics.faithfulness_score:.4f}")
        print(f"  Faithfulness ratio       : {metrics.faithfulness_ratio:.2f}")
    print(f"\nOutputs saved to: {args.output_dir}")
    return explanation, metrics


# ── Aggregation comparison ───────────────────────────────────────────────────

def run_aggregation_comparison(args):
    """Run all three aggregation methods and print a side-by-side comparison."""
    from cmge import CMGEPipeline, CMGEConfig

    methods = ["uniform", "gradient", "rollout"]
    results = {}

    for method in methods:
        print(f"\n{'='*60}")
        print(f"Running aggregation method: {method.upper()}")
        print(f"{'='*60}")

        out_dir = os.path.join(args.output_dir, f"method_{method}")
        os.makedirs(out_dir, exist_ok=True)

        config = CMGEConfig(
            model_name=args.model,
            max_new_tokens=args.max_new_tokens,
            aggregation_method=method,
            max_frames=args.max_frames,
            output_dir=out_dir,
        )
        if args.dtype:
            config.torch_dtype = args.dtype

        pipeline = CMGEPipeline(config)
        explanation, metrics = pipeline.run_full(
            video_path=args.video,
            query=args.query,
            output_dir=out_dir,
            run_faithfulness=False,  # skip for speed in comparison mode
        )
        results[method] = metrics

    # Print comparison table
    print("\n" + "=" * 60)
    print("Aggregation Method Comparison")
    print("=" * 60)
    print(f"{'Method':<12} {'RGS':>8} {'Mean Conf':>10} {'WG':>5} {'PG':>5} {'UG':>5}")
    print("-" * 60)
    for method, m in results.items():
        print(
            f"{method:<12} "
            f"{m.response_grounding_score:>8.4f} "
            f"{m.mean_confidence:>10.4f} "
            f"{m.num_well_grounded:>5} "
            f"{m.num_partially_grounded:>5} "
            f"{m.num_ungrounded:>5}"
        )
    print("=" * 60)
    print(
        "RGS = Response Grounding Score, "
        "WG = Well-Grounded, PG = Partially-Grounded, UG = Ungrounded"
    )


# ── Argument parsing ─────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="CMGE — Cross-Modal Grounding Explanations demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input (mutually exclusive: provide a video path OR use the built-in sample)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--video", type=str, default=None,
        help="Path to a video file (.mp4, .avi, etc.)",
    )
    input_group.add_argument(
        "--use-sample", action="store_true",
        help="Generate and use a synthetic sample video for quick testing",
    )

    parser.add_argument(
        "--query", type=str,
        default="What is happening in this video?",
        help="Text query / question to ask about the video",
    )
    parser.add_argument(
        "--response", type=str, default=None,
        help="Override VLM response (skip generation, explain this text instead)",
    )

    # Model
    parser.add_argument(
        "--model", type=str,
        default="Qwen/Qwen2-VL-2B-Instruct",
        help="HuggingFace model ID",
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="Torch dtype for model weights",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=256,
        help="Maximum new tokens for VLM generation",
    )
    parser.add_argument(
        "--max-frames", type=int, default=32,
        help="Maximum frames to sample from the video",
    )

    # Attention aggregation
    parser.add_argument(
        "--aggregation", type=str, default="gradient",
        choices=["uniform", "gradient", "rollout"],
        help="Attention aggregation method",
    )
    parser.add_argument(
        "--compare-aggregations", action="store_true",
        help="Run all three aggregation methods and compare results",
    )

    # Evaluation
    parser.add_argument(
        "--skip-faithfulness", action="store_true",
        help="Skip faithfulness evaluation (saves time / GPU memory)",
    )

    # Output
    parser.add_argument(
        "--output-dir", type=str, default="./cmge_outputs",
        help="Directory for saving outputs (heatmaps, dashboard, metrics report)",
    )

    return parser.parse_args()


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Resolve video path
    if args.use_sample:
        os.makedirs(args.output_dir, exist_ok=True)
        sample_path = os.path.join(args.output_dir, "sample_video.mp4")
        print(f"Creating synthetic sample video at: {sample_path}")
        args.video = create_sample_video(sample_path)
        print("  Done.\n")
    elif args.video is None:
        print("Error: provide --video <path> or use --use-sample for a synthetic test video.")
        sys.exit(1)

    if not os.path.isfile(args.video):
        print(f"Error: video file not found: {args.video}")
        sys.exit(1)

    if args.compare_aggregations:
        run_aggregation_comparison(args)
    else:
        run_single_explanation(args)


if __name__ == "__main__":
    main()
