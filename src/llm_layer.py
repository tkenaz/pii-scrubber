"""
LLM Layer for PII Detection

Provides two backends:
- TransformersLLMLayer (default): Local model via HuggingFace, zero API calls
- OllamaLLMLayer (legacy): Local model via Ollama HTTP API

Both run completely locally - no data leaves the machine.
"""

import json
import requests
from typing import List

from .types import PIIVerification, ContextualPII


OLLAMA_API = "http://localhost:11434/api/generate"



class OllamaLLMLayer:
    """
    LLM-based PII detection using Ollama.
    
    Usage:
        layer = OllamaLLMLayer()
        layer.check_connection()
        
        # Verify regex candidates
        verified = layer.verify_candidates(text, candidates)
        
        # Find contextual PII
        contextual = layer.find_contextual_pii(text)
    """
    
    # Prompt templates
    VERIFICATION_PROMPT = '''You are a PII (Personal Identifiable Information) detection expert.

Analyze the following text and determine if the marked candidate is actually PII.

Text context:
"""
{context}
"""

Candidate to verify: "{candidate}"
Suspected type: {suspected_type}

Is this actually PII? Respond in JSON format ONLY:
{{"is_pii": true/false, "pii_type": "NAME/EMAIL/PHONE/ADDRESS/SSN/DOB/FINANCIAL/MRN/HEALTH_PLAN_ID/NATIONAL_ID/NOT_PII", "confidence": 0.0-1.0, "reasoning": "brief explanation"}}

JSON only, no other text:'''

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

    def __init__(self, model: str = "llama3.2", api_url: str = OLLAMA_API):
        """
        Args:
            model: Ollama model name (default: llama3.2)
            api_url: Ollama API endpoint
        """
        self.model = model
        self.api_url = api_url
        self._loaded = False
    
    def check_connection(self) -> bool:
        """Check if Ollama is running and model is available"""
        try:
            response = requests.post(
                self.api_url,
                json={"model": self.model, "prompt": "hi", "stream": False},
                timeout=30
            )
            if response.status_code == 200:
                self._loaded = True
                print(f"Ollama connected: {self.model}")
                return True
        except requests.exceptions.ConnectionError:
            print("Ollama not running. Start with: ollama serve")
        except Exception as e:
            print(f"Ollama error: {e}")
        return False
    
    def load_model(self, model_id: str = None):
        """Alias for check_connection for API compatibility"""
        if model_id:
            self.model = model_id
        return self.check_connection()
    
    def _generate(self, prompt: str, timeout: int = 60) -> str:
        """Generate response from Ollama"""
        try:
            response = requests.post(
                self.api_url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0}  # Deterministic
                },
                timeout=timeout
            )
            if response.status_code == 200:
                return response.json().get("response", "")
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
            response = self._generate(prompt, timeout=90)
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


# Import TransformersLLMLayer for default backend
from .transformers_llm import TransformersLLMLayer

# Default: TransformersLLMLayer (Apertus-8B, zero API calls)
# Fallback: OllamaLLMLayer (requires `ollama serve`)
LLMLayer = TransformersLLMLayer
