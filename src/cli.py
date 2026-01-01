#!/usr/bin/env python3
"""
PII Scrubber CLI

Usage:
    # Scrub a folder (regex-only, fast)
    python -m src.cli --input ./documents --output ./clean --mode regex_only
    
    # Scrub a folder (full mode with LLM)
    python -m src.cli --input ./documents --output ./clean --mode full
    
    # Scrub a single file
    python -m src.cli --input ./doc.txt --output ./clean/doc.txt --mode regex_only
"""

import argparse
import sys
from pathlib import Path

from .scrubber import PIIScrubber


def main():
    parser = argparse.ArgumentParser(
        description="PII Scrubber - Remove personal data from documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --input ./data --output ./clean
  %(prog)s --input ./data --output ./clean --mode regex_only
  %(prog)s --input file.txt --output clean_file.txt
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input file or folder"
    )
    
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output file or folder"
    )
    
    parser.add_argument(
        "--mode", "-m",
        choices=["regex_only", "full"],
        default="full",
        help="Detection mode: regex_only (fast) or full (regex + LLM, accurate)"
    )
    
    parser.add_argument(
        "--model",
        default=None,
        help="Custom model ID for LLM (default: swiss-ai/Apertus-8B-Instruct-2509)"
    )
    
    parser.add_argument(
        "--extensions", "-e",
        nargs="+",
        default=[".txt", ".json", ".csv", ".md"],
        help="File extensions to process (default: .txt .json .csv .md)"
    )
    
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.0,
        help="Minimum regex confidence (0.0-1.0, default: 0.0)"
    )
    
    parser.add_argument(
        "--no-mapping",
        action="store_true",
        help="Don't save mapping.json"
    )
    
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Don't save report.json"
    )
    
    args = parser.parse_args()
    
    # Validate input exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input path does not exist: {args.input}")
        sys.exit(1)
    
    # Initialize scrubber
    print(f"PII Scrubber")
    print(f"  Mode: {args.mode}")
    print(f"  Input: {args.input}")
    print(f"  Output: {args.output}")
    print()
    
    scrubber = PIIScrubber(mode=args.mode, min_confidence=args.min_confidence)
    
    # Load model if full mode
    if args.mode == "full":
        print("Loading LLM model (this may take a while)...")
        try:
            scrubber.load_model(args.model)
        except Exception as e:
            print(f"Failed to load model: {e}")
            print("Falling back to regex_only mode")
            scrubber = PIIScrubber(mode="regex_only", min_confidence=args.min_confidence)
    
    # Process
    if input_path.is_file():
        # Single file
        print(f"Processing single file: {input_path.name}")
        result = scrubber.scrub_file(str(input_path), args.output)
        
        print(f"\nResults:")
        print(f"  PII found: {result.stats['total_found']}")
        print(f"  By type: {result.stats['by_type']}")
        print(f"  Output: {args.output}")
        
    else:
        # Folder
        print(f"Processing folder: {input_path}")
        print(f"  Extensions: {args.extensions}")
        print()
        
        result = scrubber.scrub_folder(
            str(input_path),
            args.output,
            extensions=args.extensions,
            save_mapping=not args.no_mapping,
            save_report=not args.no_report
        )
        
        print(f"\n{'='*50}")
        print(f"Summary:")
        print(f"  Files processed: {result.processed}")
        print(f"  Files failed: {result.failed}")
        print(f"  Total PII found: {result.total_pii_found}")
        print(f"  By type: {result.by_type}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
