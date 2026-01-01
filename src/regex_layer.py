"""
Regex Layer for PII Detection

First pass: finds candidates by patterns.
Does NOT make final decisions - that's LLM's job.
Returns text positions + suspected PII type for LLM to verify.

DESIGN PRINCIPLES:
- Context is king: prefer patterns with surrounding context
- Avoid bare number patterns: "5 digits" alone catches too much junk
- Confidence reflects reliability: high = almost certain, low = needs LLM verification
- Multi-language: EN, DE, FR, CH patterns where practical
"""

import re
from typing import List

from .types import PIIType, PIICandidate



class RegexPatterns:
    """
    Regex patterns for PII detection.
    
    Format: (pattern, confidence, name)
    Confidence guide:
    - 0.9+: Almost certain (specific format like email, SSN with dashes)
    - 0.7-0.9: High (clear context like "Name:", phone formats)
    - 0.5-0.7: Medium (needs LLM verification)
    - <0.5: Low (very broad patterns, many false positives)
    """
    
    # ==================== EMAIL ====================
    # Unambiguous format - high confidence
    EMAIL = [
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', 0.95, "email_standard"),
    ]
    
    # ==================== PHONE ====================
    PHONE = [
        # International: +1-234-567-8900
        (r'\+\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{2,4}[-.\s]?\d{2,4}(?:[-.\s]?\d{2,4})?', 0.85, "phone_intl"),
        # US: (123) 456-7890 or 123-456-7890
        (r'\(?\d{3}\)[-.\s]?\d{3}[-.\s]?\d{4}\b', 0.80, "phone_us_parens"),
        (r'\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b', 0.80, "phone_us_dashed"),
        # Swiss: 079 123 45 67 or 044 123 45 67
        (r'\b0\d{2}\s\d{3}\s\d{2}\s\d{2}\b', 0.85, "phone_swiss"),
        # German: 0123 456789 or 0123/456789
        (r'\b0\d{3,4}[-.\s/]\d{5,8}\b', 0.75, "phone_de"),
        # With label (stop at newline)
        (r'(?:phone|tel|telephone|mobile|cell|fax|telefon|handy)[:\s]+[\d\s\-\+\(\)]{7,20}(?=\s*[\n,]|$)', 0.80, "phone_labeled"),
    ]
    
    # ==================== SSN (US) ====================
    # Strict format only - no bare 9 digits
    SSN = [
        (r'\b\d{3}-\d{2}-\d{4}\b', 0.90, "ssn_dashed"),
        (r'(?:SSN|Social\s+Security)[:\s#]*\d{3}[-\s]?\d{2}[-\s]?\d{4}', 0.85, "ssn_labeled"),
    ]
    
    # ==================== FINANCIAL ====================
    FINANCIAL = [
        # Full credit cards (Visa, MC, Amex)
        (r'\b4\d{3}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', 0.90, "cc_visa"),
        (r'\b5[1-5]\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', 0.90, "cc_mastercard"),
        (r'\b3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}\b', 0.90, "cc_amex"),
        # Partial card with context: "ending in 4532"
        (r'(?:ending\s+in|last\s+(?:4|four)\s*(?:digits)?)[:\s]*\d{4}\b', 0.85, "cc_partial"),
        # IBAN: 2 letters + 2 digits + more
        (r'\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b', 0.75, "iban"),
        # Account with label
        (r'(?:account|acct|konto)[:\s#]*\d{8,17}', 0.70, "account_labeled"),
    ]
    
    # ==================== DOB ====================
    DOB = [
        # ISO: 1985-01-15
        (r'\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\b', 0.80, "dob_iso"),
        # US: 01/15/1985
        (r'\b(?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])[-/](?:19|20)\d{2}\b', 0.75, "dob_us"),
        # EU: 15.01.1985 or 15/01/1985
        (r'\b(?:0[1-9]|[12]\d|3[01])[-./](?:0[1-9]|1[0-2])[-./](?:19|20)\d{2}\b', 0.75, "dob_eu"),
        # With EN label
        (r'(?:DOB|date\s+of\s+birth|birthdate|born)[:\s]+[\d./-]+', 0.85, "dob_labeled_en"),
        # With DE label
        (r'(?:Geburtsdatum|Geb\.?|geboren\s+am?)[:\s]+[\d./-]+', 0.85, "dob_labeled_de"),
    ]
    
    # ==================== ADDRESS ====================
    # Be CONSERVATIVE - require clear context, no bare ZIP codes
    ADDRESS = [
        # US street: "123 Main Street" (require street type suffix)
        (r'\b\d{1,5}\s+[A-Za-z]+(?:\s+[A-Za-z]+)?\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct|Place|Pl|Circle|Cir)\.?\b', 0.80, "addr_us_street"),
        # Apartment with context
        (r'(?:Apt|Apartment|Unit|Suite|Ste)\.?\s*#?\s*\d+\w?\b', 0.70, "addr_unit"),
        # US ZIP only after state: ", CA 94102"
        (r',\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?', 0.75, "zip_after_state"),
        # UK postcode (specific format)
        (r'\b[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2}\b', 0.75, "postcode_uk"),
        # German street: Bahnhofstrasse 42
        (r'\b[A-Za-zäöüÄÖÜß]+(?:straße|strasse|weg|platz|gasse|allee)\s+\d+[a-z]?\b', 0.80, "addr_german"),
        # With label (catches Swiss "8001 Zürich" format too)
        (r'(?:address|adresse|anschrift)[:\s]+[^\n]{10,60}', 0.65, "addr_labeled"),
    ]
    
    # ==================== MEDICAL ====================
    MRN = [
        # With EN label
        (r'(?:MRN|Medical\s+Record|Patient\s+ID|Chart)[:\s#]+\d{5,12}', 0.85, "mrn_en"),
        # With DE label
        (r'(?:Patientennummer|Pat\.?\s*-?\s*Nr\.?|Fallnummer)[:\s#]+\d{5,12}', 0.85, "mrn_de"),
    ]
    
    HEALTH_PLAN_ID = [
        # EN labels
        (r'(?:Member|Subscriber|Policy|Insurance|Plan)\s*(?:ID|Number|#|No)?[:\s#]+[A-Z0-9]{6,15}', 0.80, "health_en"),
        (r'(?:Group|Rx\s*Bin|BIN)[:\s#]+\d{5,10}', 0.75, "rx_bin"),
        # DE labels
        (r'(?:Versicherungsnummer|Versicherungs-Nr|Krankenkasse)[:\s]+[A-Z0-9-]{6,20}', 0.80, "health_de"),
    ]
    
    NATIONAL_ID = [
        # With labels
        (r'(?:Passport|ID|License)[:\s#]+[A-Z0-9]{6,12}', 0.70, "id_labeled_en"),
        (r'(?:Ausweis|Führerschein|Personalausweis)[:\s#]+[A-Z0-9]{6,12}', 0.75, "id_labeled_de"),
        # UK National Insurance: AB123456C
        (r'\b[A-Z]{2}\d{6}[A-Z]\b', 0.80, "ni_uk"),
        # Swiss AHV: 756.1234.5678.90
        (r'\b756\.\d{4}\.\d{4}\.\d{2}\b', 0.95, "ahv_swiss"),
        (r'(?:AHV|AVS)[:\s-]*756\d{10}', 0.90, "ahv_labeled"),
    ]
    
    # ==================== NAMES ====================
    # HARDEST category - require context, strict boundaries
    # Key: [^\n]* limits to same line, {0,1} means max 2 words total
    NAME = [
        # "Name: FirstName LastName" - stop at newline or comma
        (r'(?:Name)[:\s]+([A-ZÀ-Ÿ][a-zà-ÿ]+\s+[A-ZÀ-Ÿ][a-zà-ÿ]+)(?=\s*[\n,]|$)', 0.85, "name_label"),
        # With titles: "Mr. Smith" or "Dr. Maria Garcia" (max 3 words after title)
        (r'\b(?:Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Herr|Frau)\.?\s+([A-ZÀ-Ÿ][a-zà-ÿ]+(?:\s+[A-ZÀ-Ÿ][a-zà-ÿ]+){0,1})(?=[\s,.\n]|$)', 0.85, "name_titled"),
        # "Patient: FirstName LastName" or "Patient Name: ..."
        (r'(?:Patient|Client|Customer|Kunde)(?:\s+Name)?[:\s]+([A-ZÀ-Ÿ][a-zà-ÿ]+\s+[A-ZÀ-Ÿ][a-zà-ÿ]+)(?=\s*[\n,]|$)', 0.80, "name_role"),
        # "From: Name" in emails (stop at newline)
        (r'(?:From|To|Von|An)[:\s]+([A-ZÀ-Ÿ][a-zà-ÿ]+\s+[A-ZÀ-Ÿ][a-zà-ÿ]+)(?=\s*[\n<]|$)', 0.75, "name_email_header"),
        # "Dear Name," (stop at comma)
        (r'Dear\s+(?!Sir|Madam|Team|All|Customer|Support)([A-ZÀ-Ÿ][a-zà-ÿ]+(?:\s+[A-ZÀ-Ÿ][a-zà-ÿ]+)?)(?=\s*[,\n])', 0.75, "name_dear"),
        # Signature: "regards,\nName"
        (r'(?:regards|sincerely|cheers|thanks|best)[,\s]*\n\s*([A-ZÀ-Ÿ][a-zà-ÿ]+(?:\s+[A-ZÀ-Ÿ][a-zà-ÿ]+)?)(?=\s*[\n]|$)', 0.75, "name_signature"),
    ]



class RegexLayer:
    """
    First-pass PII detection using regex patterns.
    
    Usage:
        layer = RegexLayer()
        candidates = layer.find_candidates(text)
    """
    
    def __init__(self, min_confidence: float = 0.0):
        """
        Args:
            min_confidence: Minimum confidence to include (0.0-1.0)
        """
        self.min_confidence = min_confidence
        self.patterns = self._compile_patterns()
    
    def _compile_patterns(self) -> dict:
        """Compile all regex patterns"""
        compiled = {}
        pattern_groups = [
            (PIIType.EMAIL, RegexPatterns.EMAIL),
            (PIIType.PHONE, RegexPatterns.PHONE),
            (PIIType.SSN, RegexPatterns.SSN),
            (PIIType.FINANCIAL, RegexPatterns.FINANCIAL),
            (PIIType.DOB, RegexPatterns.DOB),
            (PIIType.ADDRESS, RegexPatterns.ADDRESS),
            (PIIType.MRN, RegexPatterns.MRN),
            (PIIType.HEALTH_PLAN_ID, RegexPatterns.HEALTH_PLAN_ID),
            (PIIType.NATIONAL_ID, RegexPatterns.NATIONAL_ID),
            (PIIType.NAME, RegexPatterns.NAME),
        ]
        
        for pii_type, patterns in pattern_groups:
            # NAME patterns: NO IGNORECASE (need to distinguish First vs first)
            # Other patterns: IGNORECASE for flexibility
            if pii_type == PIIType.NAME:
                flags = re.MULTILINE
            else:
                flags = re.IGNORECASE | re.MULTILINE
            
            compiled[pii_type] = [
                (re.compile(pattern, flags), confidence, name)
                for pattern, confidence, name in patterns
            ]
        
        return compiled
    
    def find_candidates(self, text: str) -> List[PIICandidate]:
        """Find all PII candidates in text."""
        candidates = []
        
        for pii_type, patterns in self.patterns.items():
            for compiled_pattern, confidence, pattern_name in patterns:
                if confidence < self.min_confidence:
                    continue
                    
                for match in compiled_pattern.finditer(text):
                    # Use group(1) if exists (captured group), else group(0)
                    matched_text = match.group(1) if match.lastindex and match.group(1) else match.group(0)
                    
                    # Calculate actual position for captured group
                    if match.lastindex and match.group(1):
                        start = match.start(1)
                        end = match.end(1)
                    else:
                        start = match.start()
                        end = match.end()
                    
                    candidate = PIICandidate(
                        text=matched_text,
                        pii_type=pii_type,
                        start=start,
                        end=end,
                        confidence=confidence,
                        pattern_name=pattern_name
                    )
                    candidates.append(candidate)
        
        # Remove duplicates (overlapping matches)
        candidates = self._deduplicate(candidates)
        
        # Sort by position
        candidates.sort(key=lambda c: c.start)
        
        return candidates
    
    def _deduplicate(self, candidates: List[PIICandidate]) -> List[PIICandidate]:
        """Remove overlapping candidates, keeping highest confidence"""
        if not candidates:
            return []
        
        # Sort by start, then by confidence desc
        sorted_candidates = sorted(candidates, key=lambda c: (c.start, -c.confidence))
        
        result = []
        last_end = -1
        
        for candidate in sorted_candidates:
            if candidate.start >= last_end:
                result.append(candidate)
                last_end = candidate.end
        
        return result
    
    def get_stats(self, candidates: List[PIICandidate]) -> dict:
        """Get statistics about found candidates"""
        stats = {
            "total": len(candidates),
            "by_type": {},
            "by_confidence": {"high": 0, "medium": 0, "low": 0}
        }
        
        for c in candidates:
            t = c.pii_type.value
            stats["by_type"][t] = stats["by_type"].get(t, 0) + 1
            
            if c.confidence >= 0.8:
                stats["by_confidence"]["high"] += 1
            elif c.confidence >= 0.5:
                stats["by_confidence"]["medium"] += 1
            else:
                stats["by_confidence"]["low"] += 1
        
        return stats
    
    def annotate_text(self, text: str, candidates: List[PIICandidate]) -> str:
        """Return text with PII marked: [TYPE:text] or [TYPE?:text] for low confidence"""
        if not candidates:
            return text
        
        result = text
        for c in reversed(candidates):
            marker = "?" if c.confidence < 0.7 else ""
            tag = f"[{c.pii_type.value}{marker}:{c.text}]"
            result = result[:c.start] + tag + result[c.end:]
        
        return result


# ==================== TESTING ====================

def test_regex_layer():
    """Test with sample documents"""
    
    # Test 1: Medical note
    medical = """
Patient Name: John Smith
MRN: 123456789
DOB: 01/15/1985
Phone: 555-123-4567
Email: john.smith@email.com

Mr. Smith reports that the cough started gradually.
Patient lives at 123 Main Street, Springfield.

Insurance: Member ID ABC123456789
SSN: 123-45-6789
"""
    
    # Test 2: Business email
    email = """
From: Maria Gonzalez
To: support@vendor.com
Subject: Invoice Issue

Dear Support Team,

Name: Maria Gonzalez
Phone: +1 (415) 555-0123
Address: 456 Oak Avenue, Suite 200, San Francisco, CA 94102

My credit card ending in 4532 was charged.

Best regards,
Maria Gonzalez
Employee ID: EMP-78234
"""
    
    # Test 3: German document
    german = """
Kundeninformation

Name: Hans Müller
Geburtsdatum: 15.03.1978
Adresse: Bahnhofstrasse 42, 8001 Zürich
Telefon: +41 44 123 45 67
E-Mail: hans.mueller@email.ch

Versicherungsnummer: CH-123-456-789
AHV-Nummer: 756.1234.5678.90
"""
    
    layer = RegexLayer()
    
    for name, text in [("Medical", medical), ("Email", email), ("German", german)]:
        print(f"\n{'='*50}")
        print(f"TEST: {name}")
        print(f"{'='*50}")
        
        candidates = layer.find_candidates(text)
        stats = layer.get_stats(candidates)
        
        print(f"\nFound {stats['total']} candidates:")
        for c in candidates:
            conf_mark = "✓" if c.confidence >= 0.7 else "?"
            print(f"  {conf_mark} [{c.pii_type.value}] '{c.text[:40]}...' ({c.confidence:.2f}, {c.pattern_name})")
        
        print(f"\nBy type: {stats['by_type']}")


if __name__ == "__main__":
    test_regex_layer()
