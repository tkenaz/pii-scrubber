"""
PII Scrubber - Common Types

Shared dataclasses used across regex and LLM layers.
"""

from dataclasses import dataclass
from enum import Enum


class PIIType(Enum):
    """Types of PII we detect"""
    NAME = "NAME"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    ADDRESS = "ADDRESS"
    SSN = "SSN"
    DOB = "DOB"
    FINANCIAL = "FINANCIAL"
    MRN = "MRN"  # Medical Record Number
    HEALTH_PLAN_ID = "HEALTH_PLAN_ID"
    NATIONAL_ID = "NATIONAL_ID"
    OTHER = "OTHER"


@dataclass
class PIICandidate:
    """A potential PII match from regex layer"""
    text: str
    pii_type: PIIType
    start: int
    end: int
    confidence: float
    pattern_name: str


@dataclass
class PIIVerification:
    """Result of LLM verification for a candidate"""
    original_text: str
    is_pii: bool
    pii_type: str
    confidence: float
    reasoning: str


@dataclass
class ContextualPII:
    """PII found by LLM that regex missed"""
    text: str
    pii_type: str
    start: int
    end: int
    reasoning: str
