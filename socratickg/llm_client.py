"""Local Qwen3-14B inference via transformers and response parsing utilities."""

import json
import re
import threading
from typing import Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import config


_model = None
_tokenizer = None
_lock = threading.Lock()


def get_model_and_tokenizer():
    """Lazily load the model and tokenizer once (thread-safe)."""
    global _model, _tokenizer
    if _model is None:
        with _lock:
            if _model is None:  # double-check after acquiring lock
                print(f"Loading model: {config.MODEL_NAME} ...")
                _tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
                _model = AutoModelForCausalLM.from_pretrained(
                    config.MODEL_NAME,
                    torch_dtype=config.TORCH_DTYPE,
                    device_map=config.DEVICE_MAP,
                )
                _model.eval()
                print(f"Model loaded on {_model.device}")
    return _model, _tokenizer


def call_model(
    prompt: str,
    max_new_tokens: int = config.MAX_NEW_TOKENS,
    temperature: float = config.TEMPERATURE,
) -> Tuple[str, dict]:
    """Generate a response from the locally loaded model.

    Returns:
        (text, usage_dict) where usage_dict has
        {"prompt_tokens", "completion_tokens", "total_tokens"}.
    """
    model, tokenizer = get_model_and_tokenizer()

    messages = []
    if config.SYSTEM_PROMPT:
        messages.append({"role": "system", "content": config.SYSTEM_PROMPT})
    messages.append({"role": "user", "content": prompt})

    text_input = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text_input, return_tensors="pt").to(model.device)
    prompt_tokens = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            top_p=0.8 if temperature > 0 else None,
            top_k=20 if temperature > 0 else None,
        )

    # Decode only the new tokens (skip the prompt)
    generated_ids = outputs[0][prompt_tokens:]
    completion_tokens = len(generated_ids)
    response_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    return response_text, usage


def parse_llm_json(text: str) -> list:
    """Tolerantly parse a JSON list/objects out of a possibly-messy LLM response.

    Strips markdown code fences and scans for JSON substrings, so partial
    outputs and extra prose before/after the JSON do not break parsing.
    """
    if not text:
        return []

    # Strip Qwen3 thinking blocks (<think>...</think>) before parsing
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Strip markdown code fences if present
    if "```" in text:
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1)
    text = text.strip()

    results: list[Any] = []
    decoder = json.JSONDecoder()
    while len(text) > 0:
        match = re.search(r"[\[\{]", text)
        if not match:
            break
        text = text[match.start():]
        try:
            obj, end_idx = decoder.raw_decode(text)
            if isinstance(obj, list):
                results.extend(obj)
            elif isinstance(obj, dict):
                results.append(obj)
            text = text[end_idx:].strip()
        except json.JSONDecodeError:
            text = text[1:]
    return results
