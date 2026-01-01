"""
PII Scrubber - Privacy-First Data Preparation Tool
Kenaz GmbH

Detects and removes Personal Identifiable Information from documents.
Uses local LLM (Apertus-8B) - no data leaves your machine.
"""

from .types import PIIType, PIICandidate, PIIVerification, ContextualPII
from .regex_layer import RegexLayer
from .llm_layer import LLMLayer, OllamaLLMLayer
from .transformers_llm import TransformersLLMLayer
from .scrubber import PIIScrubber, ScrubResult, BatchResult

__all__ = [
    # Main interface
    "PIIScrubber",
    "ScrubResult",
    "BatchResult",
    # Types
    "PIIType",
    "PIICandidate",
    "PIIVerification",
    "ContextualPII",
    # Layers (for advanced usage)
    "RegexLayer",
    "LLMLayer",
    "TransformersLLMLayer",
    "OllamaLLMLayer",
]

__version__ = "0.2.0"
