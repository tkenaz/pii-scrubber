# PII Scrubber

**Privacy-first PII/PHI detection and removal. Runs 100% locally — your data never leaves your machine.**

Built by [Kenaz GmbH](https://kenaz.ai) for enterprise AI data preparation.

> **Try it:** [HuggingFace Space Demo](https://huggingface.co/spaces/tkenaz/pii-scrubber
) *(coming soon)*

## The Problem

You want to fine-tune an LLM or build a RAG system, but your data contains personal information:
- Names, emails, phone numbers
- Medical records (PHI)
- Financial data, SSNs

Sending it to a cloud API for cleaning = **GDPR/HIPAA violation**.

## The Solution

PII Scrubber runs **completely locally**:
- No API calls
- No data leaves your machine
- Swiss-made LLM ([Apertus-8B](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509)) trained on compliant data
- Works in 1,800+ languages

```
Document → [Regex Layer] → [LLM Layer] → Clean Document
                ↓               ↓
           Fast patterns    Smart verification
           (email, SSN)     (contextual PII)
```

## Quick Start

### Requirements

- Python 3.11+
- ~16GB RAM (for LLM mode)
- macOS (Apple Silicon), Linux, or Windows with CUDA

### Installation

```bash
git clone https://github.com/kenaz-gmbh/pii-scrubber
cd pii-scrubber

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### First Run

```bash
# Fast mode (regex only, no model download)
python -m src.cli --input ./documents --output ./clean --mode regex_only

# Full mode (downloads ~16GB model on first run, then cached)
python -m src.cli --input ./documents --output ./clean --mode full
```

### Output

```
./clean/
├── document1.txt       # Scrubbed: "John Smith" → "[NAME_1]"
├── document2.txt
├── mapping.json        # {"[NAME_1]": "John Smith", ...}
└── report.json         # Statistics
```

## Usage Examples

```bash
# Scrub a single file
python -m src.cli -i patient_notes.txt -o clean_notes.txt

# Scrub folder with specific extensions
python -m src.cli -i ./data -o ./clean -e .txt .json .csv

# Regex-only for quick pre-filtering
python -m src.cli -i ./data -o ./clean --mode regex_only

# Use custom model
python -m src.cli -i ./data -o ./clean --model mistralai/Mistral-7B-Instruct-v0.3
```

## What Gets Detected

| Category | Examples |
|----------|----------|
| **Names** | "John Smith", "Dr. Miller", "Patient: Jane Doe" |
| **Contact** | Emails, phone numbers (US, EU, international) |
| **Identifiers** | SSN, passport, driver license, Swiss AHV |
| **Medical (PHI)** | MRN, health plan IDs, insurance numbers |
| **Financial** | Credit cards, IBAN, account numbers |
| **Dates** | Date of birth, appointment dates with context |
| **Addresses** | Street addresses, postal codes |

## Modes

| Mode | Speed | Accuracy | Use Case |
|------|-------|----------|----------|
| `regex_only` | ~100 docs/min | Good | Quick scan, pre-filtering |
| `full` | ~5 docs/min | Excellent | Final cleaning, PHI data |

## Python API

```python
from src import PIIScrubber

# Quick (regex only)
scrubber = PIIScrubber(mode="regex_only")
result = scrubber.scrub_text("Contact John at john@example.com")
print(result.clean_text)  # "Contact [NAME_1] at [EMAIL_1]"

# Accurate (regex + LLM)
scrubber = PIIScrubber(mode="full")
scrubber.load_model()  # Downloads on first run
result = scrubber.scrub_text(document)
```

## Project Structure

```
pii-scrubber/
├── src/
│   ├── types.py            # Common types
│   ├── regex_layer.py      # Pattern matching (fast)
│   ├── transformers_llm.py # Apertus-8B backend (accurate)
│   ├── llm_layer.py        # LLM interface + Ollama fallback
│   ├── scrubber.py         # Main orchestrator
│   └── cli.py              # Command line interface
├── tests/
├── requirements.txt
└── README.md
```

## Why Apertus-8B?

We use [swiss-ai/Apertus-8B-Instruct-2509](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509) because:

- **Swiss-made** — aligns with Kenaz (Swiss company)
- **Fully open** — weights, data, training details
- **Compliant** — trained respecting opt-out consent
- **Multilingual** — 1,800+ languages native
- **65K context** — handles long documents

## Enterprise Solutions

Need more?

- **On-premise deployment** — Docker, Kubernetes, air-gapped
- **Custom patterns** — industry-specific PII (legal, medical, financial)
- **Batch processing** — millions of documents
- **Integration** — API, webhooks, data pipelines
- **Compliance audit** — GDPR, HIPAA, SOC2

Contact: [kenaz.ch](https://kenaz.ai) | hello@kenaz.ch

## License

MIT License — free for commercial use.

---

*Built with care by [Kenaz GmbH](https://kenaz.ai), Switzerland*
