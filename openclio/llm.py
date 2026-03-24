from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol
import os
import re


@dataclass
class SamplingParams:
    """Backend-agnostic sampling params.

    These are intentionally similar to vLLM's names so existing config dicts can be reused.
    """

    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    seed: Optional[int] = None
    stop: Optional[List[str]] = None


@dataclass
class GeneratedText:
    text: str


@dataclass
class RequestOutput:
    outputs: List[GeneratedText]


class OpenClioLLM(Protocol):
    def generate(
        self,
        prompts: List[str],
        sampling_params: Optional[SamplingParams] = None,
        use_tqdm: bool = False,
    ) -> List[RequestOutput]:
        ...

    def get_tokenizer(self) -> Any:
        ...


class SimpleTokenizer:
    """A minimal tokenizer-like object used by OpenClio's prompt helpers.

    OpenClio's prompts were originally implemented with HF chat templates.
    For API models (Gemini), we keep the same prompt text format and supply a
    tokenizer shim providing the handful of methods OpenClio expects.
    """

    _token_re = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = True,
        return_dict: bool = True,
        return_tensors: Optional[str] = None,
        continue_final_message: bool = False,
        **_: Any,
    ) -> Any:
        prompt = "\n\n".join(
            [f"{m.get('role','user').upper()}:\n{m.get('content','')}" for m in messages]
        )
        if return_dict:
            # prompts.py expects inputs['input_ids'][0] to be decodable
            return {"input_ids": [prompt]}
        return prompt

    def encode(self, text: str) -> List[str]:
        return self._token_re.findall(text)

    def decode(self, ids: Any) -> str:
        if isinstance(ids, str):
            return ids
        if isinstance(ids, list):
            # Best-effort reconstruction.
            parts: List[str] = []
            for tok in ids:
                if not parts:
                    parts.append(str(tok))
                    continue
                if re.match(r"[^\w\s]", str(tok)):
                    parts.append(str(tok))
                else:
                    parts.append(" " + str(tok))
            return "".join(parts)
        return str(ids)


class GeminiLLM:
    """Gemini-backed OpenClioLLM using the Google Generative AI client.

    Requires an API key in `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
    """

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Gemini API key not found. Set GEMINI_API_KEY (preferred) or GOOGLE_API_KEY."
            )
        self._tokenizer = SimpleTokenizer()

        # Prefer the newer SDK if present, fall back to google-generativeai.
        self._sdk = None
        self._client = None
        try:
            from google import genai as _genai  # type: ignore

            self._sdk = "google-genai"
            self._client = _genai.Client(api_key=self.api_key)
            self._genai = _genai
        except Exception:
            import google.generativeai as _genai  # type: ignore

            self._sdk = "google-generativeai"
            _genai.configure(api_key=self.api_key)
            self._client = _genai.GenerativeModel(self.model)
            self._genai = _genai

    def get_tokenizer(self) -> SimpleTokenizer:
        return self._tokenizer

    def _to_generation_config(self, sampling_params: SamplingParams) -> Any:
        # Map OpenClio's vLLM-like names to Gemini generation config.
        max_output_tokens = getattr(sampling_params, "max_tokens", None)
        temperature = getattr(sampling_params, "temperature", None)
        top_p = getattr(sampling_params, "top_p", None)
        top_k = getattr(sampling_params, "top_k", None)
        stop = getattr(sampling_params, "stop", None)

        if self._sdk == "google-genai":
            # google-genai types live under genai.types
            return self._genai.types.GenerateContentConfig(
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_sequences=stop,
            )

        # google-generativeai
        return self._genai.types.GenerationConfig(
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop_sequences=stop,
        )

    def _extract_text(self, response: Any) -> str:
        # Both SDKs expose `.text` for the common case.
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip() != "":
            return text

        # Fallback: try candidates content parts.
        candidates = getattr(response, "candidates", None)
        if candidates:
            try:
                parts = candidates[0].content.parts
                out = "".join([getattr(p, "text", "") or "" for p in parts])
                if out.strip() != "":
                    return out
            except Exception:
                pass

        return str(response)

    def generate(
        self,
        prompts: List[str],
        sampling_params: Optional[SamplingParams] = None,
        use_tqdm: bool = False,
    ) -> List[RequestOutput]:
        if sampling_params is None:
            sampling_params = SamplingParams()

        outputs: List[RequestOutput] = []
        gen_cfg = self._to_generation_config(sampling_params)

        for prompt in prompts:
            if self._sdk == "google-genai":
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=gen_cfg,
                )
            else:
                resp = self._client.generate_content(
                    prompt,
                    generation_config=gen_cfg,
                )
            outputs.append(RequestOutput(outputs=[GeneratedText(text=self._extract_text(resp))]))

        return outputs
