# CMGE — Cross-Modal Grounding Explanations for Video-Language Models

# A post-hoc explanation framework that produces **spatiotemporal grounding maps** for each
# phrase in a video-language model's response. CMGE links every noun, verb, and modifier
# in the model's output to the specific spatial regions and temporal intervals the model
# relied upon—enabling fine-grained diagnosis of grounding quality and hallucination detection.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 2. Run with a synthetic test video (no downloads needed)
python run_demo.py --use-sample

# 3. Run on your own video
python run_demo.py --video path/to/video.mp4 --query "What is happening?"

# 4. Compare all aggregation methods
python run_demo.py --video path/to/video.mp4 --query "..." --compare-aggregations
```

## Hardware Requirements

| Model | VRAM | Recommended GPU |
|-------|------|-----------------|
| Qwen2-VL-2B-Instruct (default) | ~8 GB | RTX 3090 / A5000 |
| Qwen2-VL-7B-Instruct | ~18 GB | A100 40GB |

Use `--dtype float16` on older GPUs that don't support bfloat16.

## Architecture

```
Video + Query
     │
     ▼
┌──────────────────────────────┐
│  1. VLM Response Generation  │  Qwen2-VL generates free-form text
└──────────┬───────────────────┘
           │
     ▼                    ▼
┌─────────────────┐  ┌───────────────────────────────────┐
│ 2. Phrase        │  │ 3. Attention Extraction            │
│    Extraction    │  │    (teacher-forcing forward pass)  │
│    (spaCy NLP)   │  │    → cross-modal attention matrix  │
└────────┬────────┘  └──────────────┬────────────────────┘
         │                          │
         └──────────┬───────────────┘
                    ▼
        ┌─────────────────────────┐
        │ 4. Grounding Computation │
        │  • phrase-level pooling  │
        │  • spatial map per frame │
        │  • temporal interval     │
        │  • confidence score      │
        └───────────┬─────────────┘
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
┌─────────────────┐   ┌─────────────────┐
│ 5. Evaluation    │   │ 6. Visualization │
│  • faithfulness  │   │  • heatmaps      │
│  • ins/del AUC   │   │  • temporal plot  │
│  • statistics    │   │  • dashboard      │
└─────────────────┘   └─────────────────┘
```

## Attention Aggregation Methods

The framework supports three strategies for combining attention across layers and heads:

- **Uniform**: Simple average across all layers and heads. Fast, solid baseline.
- **Gradient-weighted**: Weights each layer's attention by the gradient of the output
  log-probability, giving higher weight to layers that most influence the output.
  Generally produces the most faithful grounding maps.
- **Rollout**: Iteratively multiplies attention matrices across layers with residual
  connections, capturing indirect attention paths. Best for tracing deep token dependencies.

Use `--compare-aggregations` to run all three and see a side-by-side comparison.

## Evaluation Metrics

### No ground-truth required
- **Grounding Confidence**: Entropy-based measure of attention concentration per phrase.
  High = focused grounding; Low = diffuse/hallucinated.
- **Faithfulness Score**: Confidence drop when masking top-attended visual tokens vs.
  random tokens. Higher ratio = more faithful explanation.
- **Insertion/Deletion AUC**: Progressive reveal/removal of tokens by attention rank.
  Steep curves = attention correctly identifies important visual evidence.

### With ground-truth annotations
- **Pointing Accuracy**: Does the attention peak fall inside the GT bounding box?
- **Spatial IoU**: Overlap between binarized attention map and GT region.
- **Weighted Spatial Recall**: Fraction of attention mass inside the GT box.
- **Temporal IoU**: Overlap between predicted and GT temporal intervals.
- **Hallucination AUROC**: How well confidence scores separate hallucinated from
  factual phrases (requires hallucination labels).

## Output Structure

```
cmge_outputs/
├── dashboard.png              # Summary visualization
├── metrics_report.txt         # All computed metrics
├── phrase_00_the_man.png      # Per-phrase grounding maps
├── phrase_01_is_repairing.png
├── phrase_02_a_bicycle.png
└── ...
```

## Extending to Other Models

To add a new VLM, you need to modify `attention_extractor.py`:

1. Update `_identify_token_ranges()` to find visual tokens for your model's tokenization.
2. Ensure the model is loaded with `attn_implementation="eager"` for attention extraction.
3. Map visual token indices back to (frame, height, width) using your model's grid info.

The rest of the pipeline (phrase extraction, grounding computation, metrics, visualization)
is model-agnostic and works without changes.

## Citation

If you use CMGE in your research, please cite:

```bibtex
@article{cmge2026,
  title={Cross-Modal Grounding Explanations for Video-Language Models},
  year={2026}
}
```

## License

MIT License
