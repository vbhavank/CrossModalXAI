"""
CMGE — Cross-Modal Grounding Explanations for Video-Language Models
====================================================================
A post-hoc explanation framework that produces spatiotemporal grounding maps
for each phrase in a VLM's response, enabling fine-grained diagnosis of
visual grounding quality and hallucination detection.
"""

from .config import CMGEConfig
from .pipeline import CMGEPipeline
from .grounding import GroundingMap, CMGEExplanation, GroundingCategory
from .phrase_extractor import Phrase, PhraseType
from .metrics import GroundingMetrics

__version__ = "0.1.0"
__all__ = [
    "CMGEConfig",
    "CMGEPipeline",
    "GroundingMap",
    "CMGEExplanation",
    "GroundingCategory",
    "Phrase",
    "PhraseType",
    "GroundingMetrics",
]
