"""
PII Scrubber - Main Module

Combines regex and LLM layers to detect and remove PII from documents.

Usage:
    scrubber = PIIScrubber()
    scrubber.load_model()  # Only needed for LLM mode
    
    result = scrubber.scrub_text(text)
    # result.clean_text - scrubbed text
    # result.mapping - what was replaced
    # result.stats - statistics
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from .types import PIIType, PIICandidate, PIIVerification, ContextualPII
from .regex_layer import RegexLayer
from .llm_layer import LLMLayer


@dataclass
class ScrubResult:
    """Result of scrubbing a single document"""
    original_text: str
    clean_text: str
    mapping: Dict[str, str]  # placeholder -> original
    pii_found: List[dict]    # Details of each PII found
    stats: dict


@dataclass
class BatchResult:
    """Result of scrubbing multiple documents"""
    processed: int
    failed: int
    total_pii_found: int
    by_type: Dict[str, int]
    files: List[dict]  # Per-file results
    errors: List[dict]



class PIIScrubber:
    """
    Main class for PII detection and removal.
    
    Modes:
    - regex_only: Fast, uses only regex patterns. May have false positives.
    - full: Uses regex + LLM. More accurate but slower.
    """
    
    def __init__(self, mode: str = "full", min_confidence: float = 0.0):
        """
        Args:
            mode: "regex_only" or "full" (regex + LLM)
            min_confidence: Minimum regex confidence to consider (0.0-1.0)
        """
        self.mode = mode
        self.regex_layer = RegexLayer(min_confidence=min_confidence)
        self.llm_layer = None
        
        if mode == "full":
            self.llm_layer = LLMLayer()
    
    def load_model(self, model_id: str = None):
        """Load LLM model. Required for 'full' mode."""
        if self.llm_layer:
            self.llm_layer.load_model(model_id)
    
    def scrub_text(self, text: str, verify_with_llm: bool = True) -> ScrubResult:
        """
        Scrub PII from text.
        
        Args:
            text: Document text to scrub
            verify_with_llm: If True and mode is 'full', verify candidates with LLM
            
        Returns:
            ScrubResult with clean text, mapping, and stats
        """
        # Step 1: Find candidates with regex
        candidates = self.regex_layer.find_candidates(text)
        
        # Step 2: If full mode, verify with LLM and find additional PII
        confirmed_pii = []
        
        if self.mode == "full" and self.llm_layer and self.llm_layer._loaded and verify_with_llm:
            # Verify regex candidates
            verifications = self.llm_layer.verify_candidates(text, candidates)
            
            for candidate, verification in zip(candidates, verifications):
                if verification.is_pii:
                    confirmed_pii.append({
                        "text": candidate.text,
                        "type": verification.pii_type,
                        "start": candidate.start,
                        "end": candidate.end,
                        "source": "regex+llm",
                        "confidence": verification.confidence,
                    })
            
            # Find contextual PII that regex missed
            contextual = self.llm_layer.find_contextual_pii(text)
            for ctx in contextual:
                # Check if not already found
                if not any(p["start"] == ctx.start for p in confirmed_pii):
                    confirmed_pii.append({
                        "text": ctx.text,
                        "type": ctx.pii_type,
                        "start": ctx.start,
                        "end": ctx.end,
                        "source": "llm_contextual",
                        "confidence": 0.8,  # LLM found it
                    })
        else:
            # Regex only mode - use all candidates above threshold
            for candidate in candidates:
                if candidate.confidence >= 0.5:  # Only medium+ confidence
                    confirmed_pii.append({
                        "text": candidate.text,
                        "type": candidate.pii_type.value,
                        "start": candidate.start,
                        "end": candidate.end,
                        "source": "regex",
                        "confidence": candidate.confidence,
                    })
        
        # Step 3: Remove overlapping PII (keep higher confidence)
        confirmed_pii = self._remove_overlaps(confirmed_pii)
        
        # Step 4: Sort by position (for replacement)
        confirmed_pii.sort(key=lambda x: x["start"])
        
        # Step 4: Replace PII with placeholders
        clean_text, mapping = self._replace_pii(text, confirmed_pii)
        
        # Step 5: Build stats
        stats = self._build_stats(confirmed_pii)
        
        return ScrubResult(
            original_text=text,
            clean_text=clean_text,
            mapping=mapping,
            pii_found=confirmed_pii,
            stats=stats
        )
    
    def _remove_overlaps(self, pii_list: List[dict]) -> List[dict]:
        """
        Remove overlapping PII entries, keeping the one with higher confidence.
        
        Two entries overlap if their [start, end) ranges intersect.
        """
        if not pii_list:
            return []
        
        # Sort by start position, then by confidence (descending)
        sorted_pii = sorted(pii_list, key=lambda x: (x["start"], -x["confidence"]))
        
        result = []
        for pii in sorted_pii:
            # Check if overlaps with any already accepted
            overlaps = False
            for accepted in result:
                # Check overlap: ranges [a_start, a_end) and [b_start, b_end) overlap
                # if a_start < b_end AND b_start < a_end
                if pii["start"] < accepted["end"] and accepted["start"] < pii["end"]:
                    overlaps = True
                    break
            
            if not overlaps:
                result.append(pii)
        
        return result
    
    def _replace_pii(self, text: str, pii_list: List[dict]) -> Tuple[str, Dict[str, str]]:
        """
        Replace PII with placeholders.
        
        Returns:
            (clean_text, mapping) where mapping is {placeholder: original}
        """
        if not pii_list:
            return text, {}
        
        # Track counters per type for unique placeholders
        counters = {}
        mapping = {}
        
        # Work backwards to preserve positions
        result = text
        for pii in reversed(pii_list):
            pii_type = pii["type"]
            
            # Get counter for this type
            if pii_type not in counters:
                counters[pii_type] = 0
            counters[pii_type] += 1
            
            # Create placeholder
            placeholder = f"[{pii_type}_{counters[pii_type]}]"
            
            # Store mapping (placeholder -> original)
            mapping[placeholder] = pii["text"]
            
            # Replace in text
            result = result[:pii["start"]] + placeholder + result[pii["end"]:]
        
        return result, mapping
    
    def _build_stats(self, pii_list: List[dict]) -> dict:
        """Build statistics about found PII"""
        stats = {
            "total_found": len(pii_list),
            "by_type": {},
            "by_source": {},
            "by_confidence": {
                "high": 0,
                "medium": 0,
                "low": 0
            }
        }
        
        for pii in pii_list:
            # By type
            pii_type = pii["type"]
            stats["by_type"][pii_type] = stats["by_type"].get(pii_type, 0) + 1
            
            # By source
            source = pii["source"]
            stats["by_source"][source] = stats["by_source"].get(source, 0) + 1
            
            # By confidence
            conf = pii["confidence"]
            if conf >= 0.8:
                stats["by_confidence"]["high"] += 1
            elif conf >= 0.5:
                stats["by_confidence"]["medium"] += 1
            else:
                stats["by_confidence"]["low"] += 1
        
        return stats
    
    def scrub_file(self, input_path: str, output_path: str = None) -> ScrubResult:
        """
        Scrub a single file.
        
        Args:
            input_path: Path to input file
            output_path: Path to save clean file (optional)
            
        Returns:
            ScrubResult
        """
        # Read file
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Scrub
        result = self.scrub_text(text)
        
        # Save if output path provided
        if output_path:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(result.clean_text)
        
        return result
    
    def scrub_folder(
        self, 
        input_folder: str, 
        output_folder: str,
        extensions: List[str] = None,
        save_mapping: bool = True,
        save_report: bool = True
    ) -> BatchResult:
        """
        Scrub all documents in a folder.
        
        Args:
            input_folder: Folder with documents to scrub
            output_folder: Folder to save clean documents
            extensions: File extensions to process (default: ['.txt', '.json', '.csv'])
            save_mapping: Save mapping.json with all replacements
            save_report: Save report.json with statistics
            
        Returns:
            BatchResult with summary
        """
        if extensions is None:
            extensions = ['.txt', '.json', '.csv', '.md']
        
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all files
        files_to_process = []
        for ext in extensions:
            files_to_process.extend(input_path.glob(f'**/*{ext}'))
        
        # Process each file
        all_mappings = {}
        file_results = []
        errors = []
        total_pii = 0
        by_type_total = {}
        
        for file_path in files_to_process:
            try:
                # Calculate relative path for output
                rel_path = file_path.relative_to(input_path)
                out_file = output_path / rel_path
                out_file.parent.mkdir(parents=True, exist_ok=True)
                
                # Scrub
                result = self.scrub_file(str(file_path), str(out_file))
                
                # Aggregate results
                file_result = {
                    "file": str(rel_path),
                    "pii_found": result.stats["total_found"],
                    "by_type": result.stats["by_type"]
                }
                file_results.append(file_result)
                
                # Aggregate mapping
                for placeholder, original in result.mapping.items():
                    key = f"{rel_path}:{placeholder}"
                    all_mappings[key] = original
                
                # Aggregate stats
                total_pii += result.stats["total_found"]
                for pii_type, count in result.stats["by_type"].items():
                    by_type_total[pii_type] = by_type_total.get(pii_type, 0) + count
                
                print(f"✓ {rel_path}: {result.stats['total_found']} PII found")
                
            except Exception as e:
                errors.append({
                    "file": str(file_path),
                    "error": str(e)
                })
                print(f"✗ {file_path}: {e}")
        
        # Save mapping
        if save_mapping and all_mappings:
            mapping_file = output_path / "mapping.json"
            with open(mapping_file, 'w', encoding='utf-8') as f:
                json.dump(all_mappings, f, indent=2, ensure_ascii=False)
            print(f"\nMapping saved to {mapping_file}")
        
        # Save report
        if save_report:
            report = {
                "timestamp": datetime.now().isoformat(),
                "input_folder": str(input_folder),
                "output_folder": str(output_folder),
                "mode": self.mode,
                "summary": {
                    "files_processed": len(file_results),
                    "files_failed": len(errors),
                    "total_pii_found": total_pii,
                    "by_type": by_type_total
                },
                "files": file_results,
                "errors": errors
            }
            report_file = output_path / "report.json"
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"Report saved to {report_file}")
        
        return BatchResult(
            processed=len(file_results),
            failed=len(errors),
            total_pii_found=total_pii,
            by_type=by_type_total,
            files=file_results,
            errors=errors
        )



# ==================== TESTING ====================

def test_scrubber():
    """Quick test of scrubber in regex-only mode"""
    
    test_text = """
    Patient Name: John Smith
    MRN: 123456789
    DOB: 01/15/1985
    Phone: 555-123-4567
    Email: john.smith@email.com
    
    Chief Complaint: Patient presents with persistent cough lasting 2 weeks.
    
    History of Present Illness:
    Mr. Smith reports that the cough started gradually and has worsened over the past week.
    He denies fever, chest pain, or shortness of breath. Patient lives at
    123 Main Street, Springfield, and works in an office environment.
    
    Medications: Lisinopril 10mg daily for hypertension.
    
    Contact patient at 555-123-4567 if urgent.
    Insurance: Member ID ABC123456789
    SSN: 123-45-6789
    """
    
    print("=== PII Scrubber Test (regex-only mode) ===\n")
    
    scrubber = PIIScrubber(mode="regex_only")
    result = scrubber.scrub_text(test_text)
    
    print("=== Statistics ===")
    print(f"Total PII found: {result.stats['total_found']}")
    print(f"By type: {result.stats['by_type']}")
    
    print("\n=== Mapping ===")
    for placeholder, original in result.mapping.items():
        print(f"  {placeholder} -> '{original}'")
    
    print("\n=== Clean Text ===")
    print(result.clean_text)
    
    return result


if __name__ == "__main__":
    test_scrubber()
