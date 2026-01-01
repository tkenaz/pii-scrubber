"""
PII Scrubber - HuggingFace Space Demo
Kenaz GmbH

This is a demo with limitations:
- Max 50KB text (for full enterprise solution, contact us)
- Regex-only mode by default (fast, no GPU needed)
- Full mode available but slower

For production use: https://kenaz.ch
"""

import gradio as gr
from src import PIIScrubber

# Limits for demo
MAX_TEXT_LENGTH = 50_000  # 50KB
MAX_TEXT_LENGTH_FULL = 10_000  # 10KB for LLM mode (slower)

# Pre-initialize regex scrubber (fast, no loading needed)
regex_scrubber = PIIScrubber(mode="regex_only")

# LLM scrubber - lazy load
llm_scrubber = None


def get_llm_scrubber():
    """Lazy load LLM scrubber (downloads model on first use)"""
    global llm_scrubber
    if llm_scrubber is None:
        llm_scrubber = PIIScrubber(mode="full")
        llm_scrubber.load_model()
    return llm_scrubber


def scrub_text(text: str, mode: str) -> tuple[str, str, str]:
    """
    Scrub PII from text.

    Returns: (clean_text, stats_text, mapping_text)
    """
    if not text or not text.strip():
        return "", "No text provided", ""

    # Check limits
    if mode == "full" and len(text) > MAX_TEXT_LENGTH_FULL:
        return (
            "",
            f"Text too long for Full mode. Max {MAX_TEXT_LENGTH_FULL:,} chars, got {len(text):,}. "
            f"Use Regex mode or contact us for enterprise solution.",
            ""
        )

    if len(text) > MAX_TEXT_LENGTH:
        return (
            "",
            f"Text too long. Max {MAX_TEXT_LENGTH:,} chars, got {len(text):,}. "
            f"Contact us for enterprise batch processing.",
            ""
        )

    try:
        # Choose scrubber
        if mode == "full":
            scrubber = get_llm_scrubber()
        else:
            scrubber = regex_scrubber

        # Scrub
        result = scrubber.scrub_text(text)

        # Format stats
        stats_lines = [
            f"**PII Found:** {result.stats['total_found']}",
            "",
            "**By Type:**"
        ]
        for pii_type, count in sorted(result.stats['by_type'].items()):
            stats_lines.append(f"- {pii_type}: {count}")

        if result.stats['total_found'] == 0:
            stats_lines = ["**No PII detected.**", "", "Text appears clean."]

        stats_text = "\n".join(stats_lines)

        # Format mapping
        if result.mapping:
            mapping_lines = ["| Placeholder | Original |", "|-------------|----------|"]
            for placeholder, original in result.mapping.items():
                # Escape for markdown table
                original_escaped = original.replace("|", "\\|").replace("\n", " ")
                if len(original_escaped) > 50:
                    original_escaped = original_escaped[:47] + "..."
                mapping_lines.append(f"| `{placeholder}` | {original_escaped} |")
            mapping_text = "\n".join(mapping_lines)
        else:
            mapping_text = "*No replacements made*"

        return result.clean_text, stats_text, mapping_text

    except Exception as e:
        return "", f"Error: {str(e)}", ""


# Example texts
EXAMPLE_MEDICAL = """Patient Name: John Smith
DOB: 01/15/1985
MRN: 123456789
Phone: (555) 123-4567
Email: john.smith@email.com

Chief Complaint: Patient presents with persistent cough lasting 2 weeks.

History of Present Illness:
Mr. Smith reports that the cough started gradually and has worsened over the past week.
He denies fever, chest pain, or shortness of breath. Patient lives at
123 Main Street, Springfield, IL 62701 and works in an office environment.

Insurance: BlueCross Member ID ABC123456789
SSN: 123-45-6789

Plan: Order chest X-ray, prescribe cough suppressant.
Follow-up in 2 weeks. Contact patient at 555-123-4567 if symptoms worsen.
"""

EXAMPLE_BUSINESS = """From: sarah.johnson@acmecorp.com
To: legal@acmecorp.com
Subject: Contract Review - Miller Industries

Hi Team,

Please review the attached contract for Miller Industries.

Key contacts:
- CEO: Robert Miller (robert.miller@millerind.com, +1-415-555-0123)
- CFO: Jennifer Adams (jadams@millerind.com)
- Address: 456 Business Park Drive, Suite 200, San Francisco, CA 94102

Bank details for wire transfer:
Account: Miller Industries LLC
IBAN: DE89370400440532013000
Swift: COBADEFFXXX

Please process payment of $125,000 by March 15, 2025.

Best regards,
Sarah Johnson
VP of Operations
SSN for tax purposes: 987-65-4321
"""

EXAMPLE_GERMAN = """Patientenakte

Name: Hans Müller
Geburtsdatum: 15.03.1978
Adresse: Bahnhofstrasse 42, 8001 Zürich
Telefon: +41 44 123 45 67
Email: hans.mueller@bluewin.ch
AHV-Nummer: 756.1234.5678.90

Diagnose: Der Patient klagt über anhaltende Kopfschmerzen.
Dr. Schmidt empfiehlt weitere Untersuchungen.

Krankenkasse: Swica, Versichertennummer: 123.456.789
"""


# Build Gradio interface
with gr.Blocks(
    title="PII Scrubber - Kenaz GmbH",
    theme=gr.themes.Soft(),
    css="""
    .disclaimer {
        background-color: #f0f9ff;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #0ea5e9;
        margin-bottom: 16px;
    }
    """
) as demo:

    gr.Markdown("""
    # PII Scrubber

    **Privacy-first PII/PHI detection and removal.** Powered by [Kenaz GmbH](https://kenaz.ch).

    <div class="disclaimer">
    <strong>Demo Limitations:</strong> Max 50KB text, regex mode only for speed.
    For enterprise batch processing with LLM verification, <a href="https://kenaz.ch">contact us</a>.
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=1):
            input_text = gr.Textbox(
                label="Input Text",
                placeholder="Paste your document here...",
                lines=15,
                max_lines=30
            )

            with gr.Row():
                mode = gr.Radio(
                    choices=["regex", "full"],
                    value="regex",
                    label="Mode",
                    info="Regex: fast, good accuracy. Full: slower, uses LLM for verification."
                )
                submit_btn = gr.Button("Scrub PII", variant="primary", scale=2)

            gr.Markdown("### Examples")
            with gr.Row():
                ex_medical = gr.Button("Medical Record", size="sm")
                ex_business = gr.Button("Business Email", size="sm")
                ex_german = gr.Button("German Document", size="sm")

        with gr.Column(scale=1):
            output_text = gr.Textbox(
                label="Clean Text",
                lines=15,
                max_lines=30,
                interactive=False
            )

            with gr.Row():
                with gr.Column():
                    stats_output = gr.Markdown(label="Statistics")
                with gr.Column():
                    mapping_output = gr.Markdown(label="Mapping")

    # Wire up events
    submit_btn.click(
        fn=scrub_text,
        inputs=[input_text, mode],
        outputs=[output_text, stats_output, mapping_output]
    )

    ex_medical.click(lambda: EXAMPLE_MEDICAL, outputs=input_text)
    ex_business.click(lambda: EXAMPLE_BUSINESS, outputs=input_text)
    ex_german.click(lambda: EXAMPLE_GERMAN, outputs=input_text)

    gr.Markdown("""
    ---

    ### How It Works

    1. **Regex Layer** — Fast pattern matching for emails, phones, SSNs, addresses
    2. **LLM Layer** *(full mode)* — Verifies candidates, finds contextual PII ("my doctor said...")
    3. **Output** — Clean text with `[NAME_1]`, `[EMAIL_1]` placeholders

    ### Enterprise Features

    - **On-premise deployment** — Your data never leaves your infrastructure
    - **Batch processing** — Millions of documents
    - **Custom patterns** — Industry-specific PII (legal, medical, financial)
    - **Compliance** — GDPR, HIPAA, SOC2 ready

    [Contact Kenaz GmbH](https://kenaz.ch) | [GitHub](https://github.com/kenaz-gmbh/pii-scrubber)
    """)


if __name__ == "__main__":
    demo.launch()
