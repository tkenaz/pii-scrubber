"""
LLM Layer for PII Detection (Transformers Backend)

Uses local model via HuggingFace Transformers - no API calls, full privacy.
Default model: swiss-ai/Apertus-8B-Instruct-2509

Supports MPS (Apple Silicon), CUDA, and CPU.
"""

import json
import torch
from typing import List

from .types import PIIVerification, ContextualPII


class TransformersLLMLayer:
    """
    LLM-based PII detection using HuggingFace Transformers.
    Runs completely locally - no data leaves the machine.

    Usage:
        layer = TransformersLLMLayer()
        layer.load_model()  # Downloads on first run

        # Verify regex candidates
        verified = layer.verify_candidates(text, candidates)

        # Find contextual PII
        contextual = layer.find_contextual_pii(text)
    """

    DEFAULT_MODEL = "swiss-ai/Apertus-8B-Instruct-2509"

    VERIFICATION_PROMPT = '''You are a PII detection expert. Determine if the candidate text is ACTUAL personal identifiable information.

IMPORTANT: "is_pii" must be TRUE only if the candidate itself identifies a real person. Medical/legal terms, section headers, and generic phrases are NOT PII.

Examples:
- Candidate: "John Smith" → {{"is_pii": true, "pii_type": "NAME", "confidence": 0.95, "reasoning": "Real person name"}}
- Candidate: "History of Present Illness" → {{"is_pii": false, "pii_type": "NOT_PII", "confidence": 0.99, "reasoning": "Medical section header, not a person's name"}}
- Candidate: "Chief Complaint" → {{"is_pii": false, "pii_type": "NOT_PII", "confidence": 0.99, "reasoning": "Medical term, not PII"}}
- Candidate: "123-45-6789" → {{"is_pii": true, "pii_type": "SSN", "confidence": 0.9, "reasoning": "SSN format"}}

Text context:
"""
{context}
"""

Candidate to verify: "{candidate}"
Suspected type: {suspected_type}

Respond with JSON only:'''

    CONTEXTUAL_PROMPT = '''You are a PII detection expert. Find ALL personal identifiable information in this text.

Look for: names, emails, phones, addresses, ID numbers (SSN, passport, medical records), dates of birth, financial info, medical info linked to people.

Text:
"""
{text}
"""

List ALL PII found. Respond in JSON format ONLY:
{{"pii_found": [{{"text": "exact text", "type": "PII_TYPE", "reasoning": "why"}}]}}

If no PII: {{"pii_found": []}}

JSON only:'''

    def __init__(self, model_id: str = None, device: str = None):
        """
        Args:
            model_id: HuggingFace model ID (default: Apertus-8B)
            device: Device to use (auto-detected if None)
        """
        self.model_id = model_id or self.DEFAULT_MODEL
        self.device = device or self._detect_device()
        self.model = None
        self.tokenizer = None
        self._loaded = False

    def _detect_device(self) -> str:
        """Auto-detect best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load_model(self, model_id: str = None) -> bool:
        """
        Load model and tokenizer. Downloads on first run.

        Args:
            model_id: Optional override for model ID
        """
        if model_id:
            self.model_id = model_id

        if self._loaded and self.model is not None:
            return True

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print(f"Loading {self.model_id} on {self.device}...")
            print("(First run will download ~16GB, subsequent runs use cache)")

            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

            # Load with appropriate dtype for device
            if self.device == "mps":
                # MPS works best with float16
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True
                )
            elif self.device == "cuda":
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=torch.bfloat16,
                    device_map="auto"
                )
            else:
                # CPU - use float32
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id,
                    dtype=torch.float32,
                    low_cpu_mem_usage=True
                )

            self._loaded = True
            print(f"Model loaded successfully on {self.device}")
            return True

        except Exception as e:
            print(f"Failed to load model: {e}")
            return False

    def check_connection(self) -> bool:
        """Alias for load_model for API compatibility with OllamaLLMLayer"""
        return self.load_model()

    def _generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        """Generate response from model"""
        if not self._loaded:
            if not self.load_model():
                return ""

        try:
            messages = [{"role": "user", "content": prompt}]

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = self.tokenizer(
                [text],
                return_tensors="pt",
                add_special_tokens=False
            ).to(self.model.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.1,  # Low for deterministic
                    do_sample=True,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id
                )

            # Decode only new tokens
            new_tokens = outputs[0][len(inputs.input_ids[0]):]
            response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

            return response.strip()

        except Exception as e:
            print(f"Generation error: {e}")
            return ""

    def _parse_json(self, text: str) -> dict:
        """Parse JSON from LLM response"""
        text = text.strip()

        # Remove markdown code blocks
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find JSON in text
            start = text.find('{')
            end = text.rfind('}') + 1
            if start >= 0 and end > start:
                try:
                    return json.loads(text[start:end])
                except:
                    pass
        return {}

    def _get_context(self, text: str, start: int, end: int, window: int = 200) -> str:
        """Get text around a position"""
        ctx_start = max(0, start - window)
        ctx_end = min(len(text), end + window)
        return text[ctx_start:ctx_end]

    def verify_candidates(self, text: str, candidates: list) -> List[PIIVerification]:
        """
        Verify regex candidates using LLM.

        Args:
            text: Full document text
            candidates: List of PIICandidate from regex layer

        Returns:
            List of PIIVerification results
        """
        results = []

        for candidate in candidates:
            context = self._get_context(text, candidate.start, candidate.end)

            prompt = self.VERIFICATION_PROMPT.format(
                context=context,
                candidate=candidate.text,
                suspected_type=candidate.pii_type.value
            )

            response = self._generate(prompt)
            parsed = self._parse_json(response)

            verification = PIIVerification(
                original_text=candidate.text,
                is_pii=parsed.get("is_pii", False),
                pii_type=parsed.get("pii_type", "NOT_PII"),
                confidence=float(parsed.get("confidence", 0.0)),
                reasoning=parsed.get("reasoning", "")
            )
            results.append(verification)

        return results

    def find_contextual_pii(self, text: str, chunk_size: int = 1500) -> List[ContextualPII]:
        """
        Find PII that regex might have missed.

        Args:
            text: Full document text
            chunk_size: Max chars per chunk

        Returns:
            List of ContextualPII found
        """
        results = []
        overlap = 200
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end]

            prompt = self.CONTEXTUAL_PROMPT.format(text=chunk)
            response = self._generate(prompt, max_new_tokens=1024)
            parsed = self._parse_json(response)

            for item in parsed.get("pii_found", []):
                pii_text = item.get("text", "")
                if not pii_text:
                    continue

                # Find position in original text
                pos = text.find(pii_text, start)
                if pos >= 0:
                    results.append(ContextualPII(
                        text=pii_text,
                        pii_type=item.get("type", "OTHER"),
                        start=pos,
                        end=pos + len(pii_text),
                        reasoning=item.get("reasoning", "")
                    ))

            start = end - overlap
            if end >= len(text):
                break

        # Deduplicate
        seen = set()
        unique = []
        for r in results:
            key = (r.text, r.start)
            if key not in seen:
                seen.add(key)
                unique.append(r)

        return unique


# ==================== TESTING ====================

def test_transformers_layer():
    """Quick test of Transformers LLM layer"""

    print("=== LLM Layer Test (Transformers) ===\n")

    layer = TransformersLLMLayer()

    print(f"Device: {layer.device}")
    print(f"Model: {layer.model_id}")

    if not layer.load_model():
        print("Failed to load model")
        return

    # Test verification
    print("\n--- Testing verification ---")
    test_context = '''
    Patient Name: John Smith
    DOB: 01/15/1985

    History of Present Illness:
    Mr. Smith reports that the cough started gradually.
    '''

    # Fake candidate
    from .types import PIICandidate, PIIType

    fake_candidate = PIICandidate(
        text="History of Present",
        pii_type=PIIType.NAME,
        start=50,
        end=68,
        confidence=0.30,
        pattern_name="test"
    )

    result = layer.verify_candidates(test_context, [fake_candidate])
    for v in result:
        print(f"  '{v.original_text}' -> is_pii: {v.is_pii}, type: {v.pii_type}")
        print(f"    reasoning: {v.reasoning}")

    # Test contextual
    print("\n--- Testing contextual PII detection ---")
    contextual = layer.find_contextual_pii(test_context)
    for pii in contextual:
        print(f"  [{pii.pii_type}] '{pii.text}'")
        print(f"    reasoning: {pii.reasoning}")

    print("\nDone!")


if __name__ == "__main__":
    test_transformers_layer()
