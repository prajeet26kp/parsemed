"""
llm.py
------
Thin wrapper around an OpenAI-compatible API.
Handles retries, JSON parsing, and token tracking.
"""

import json
import re
import time
from typing import Any, Dict, List, Optional

import openai

# Global token tracker for cost reporting
_total_input_tokens = 0
_total_output_tokens = 0

# Singleton client — reused across all calls to avoid repeated TLS handshakes
_client: Optional[openai.OpenAI] = None


def _get_client(api_key: str, base_url: Optional[str] = None) -> openai.OpenAI:
    global _client
    if _client is None:
        kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        _client = openai.OpenAI(**kwargs)
    return _client


def get_token_usage() -> Dict[str, int]:
    return {
        "input_tokens": _total_input_tokens,
        "output_tokens": _total_output_tokens,
        "total_tokens": _total_input_tokens + _total_output_tokens,
    }


def reset_token_usage():
    global _total_input_tokens, _total_output_tokens
    _total_input_tokens = 0
    _total_output_tokens = 0


def call_llm(
    llm_config: Dict[str, Any],
    messages: List[Dict[str, str]],
    response_format: Optional[str] = "json",
    max_retries: int = 3,
    retry_delay: float = 2.0,
    label: Optional[str] = None,
    max_output_tokens: int = 16384,
    debug: bool = False,
) -> str:
    """
    Make a single LLM call with streaming. Returns the full response text.

    Args:
        llm_config: dict with api_key, base_url (optional), model, temperature
        messages: list of {"role": ..., "content": ...} dicts
        response_format: "json" to request JSON output, None for plain text
        max_retries: number of retries on transient errors
        retry_delay: seconds between retries
        label: short description printed before/after the call for progress tracking
        max_output_tokens: cap on response length
        debug: if True, print full prompt text before the call
    """
    global _total_input_tokens, _total_output_tokens

    tag = f"[LLM:{label}]" if label else "[LLM]"
    model = llm_config.get("model", "?")

    total_prompt_chars = sum(len(m.get("content", "")) for m in messages)
    est_input_tokens = total_prompt_chars // 4

    print(
        f"  {tag} → {model} | ~{est_input_tokens:,} tokens in"
        f" | max_out={max_output_tokens:,}",
        flush=True,
    )

    if debug:
        print(f"\n{'─'*60}", flush=True)
        for msg in messages:
            print(f"[{msg['role'].upper()}]\n{msg['content']}\n", flush=True)
        print(f"{'─'*60}\n", flush=True)

    client = _get_client(
        api_key=llm_config.get("api_key", ""),
        base_url=llm_config.get("base_url") or None,
    )

    req_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": llm_config.get("temperature", 0.0),
        "max_tokens": max_output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if response_format == "json":
        req_kwargs["response_format"] = {"type": "json_object"}

    t0 = time.time()
    last_error = None

    for attempt in range(max_retries):
        try:
            full_text = ""
            in_tok = out_tok = 0
            first_chunk_time: Optional[float] = None
            finish_reason = None

            stream = client.chat.completions.create(**req_kwargs)

            print(f"  {tag} streaming", end="", flush=True)
            for chunk in stream:
                # Text delta
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        if first_chunk_time is None:
                            first_chunk_time = time.time()
                            ttfb = first_chunk_time - t0
                            print(f" (TTFB {ttfb:.1f}s) ", end="", flush=True)
                        full_text += delta.content
                        print(".", end="", flush=True)
                    if chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason

                # Usage (sent in final chunk when stream_options.include_usage=True)
                if chunk.usage:
                    in_tok = chunk.usage.prompt_tokens or 0
                    out_tok = chunk.usage.completion_tokens or 0

            elapsed = time.time() - t0
            print(
                f"\n  {tag} done {elapsed:.1f}s total"
                f" | {in_tok:,} in / {out_tok:,} out tokens"
                f" | finish_reason={finish_reason}",
                flush=True,
            )

            _total_input_tokens += in_tok
            _total_output_tokens += out_tok

            if finish_reason == "length":
                # Partial response — try to use it if it's valid JSON
                preview = full_text[:500] + ("..." if len(full_text) > 500 else "")
                print(
                    f"\n  {tag} WARNING: hit token limit (out_tok={out_tok},"
                    f" max={max_output_tokens}). Attempting to use partial response"
                    f" ({len(full_text)} chars).",
                    flush=True,
                )
                try:
                    parse_json_response(full_text)
                    return full_text
                except Exception:
                    raise ValueError(
                        f"Model hit token limit (finish_reason=length) and partial"
                        f" response is not parseable.\n"
                        f"  out_tok={out_tok}, max_output_tokens={max_output_tokens}\n"
                        f"  Partial response ({len(full_text)} chars):\n{preview}"
                    )

            return full_text

        except openai.RateLimitError as e:
            last_error = e
            wait = retry_delay * (2 ** attempt)
            print(f"\n  {tag} rate limit hit, waiting {wait:.0f}s...", flush=True)
            time.sleep(wait)

        except openai.APIError as e:
            last_error = e
            if attempt < max_retries - 1:
                print(f"\n  {tag} API error (attempt {attempt+1}): {e}", flush=True)
                time.sleep(retry_delay)
            else:
                raise

        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                print(f"\n  {tag} error (attempt {attempt+1}): {e}", flush=True)
                time.sleep(retry_delay)
            else:
                raise

    raise RuntimeError(f"LLM call failed after {max_retries} retries: {last_error}")


def _repair_json(text: str) -> str:
    """
    Best-effort repair of common JSON issues from LLM output:
    - Unescaped literal newlines inside string values
    - Trailing commas before } or ]
    """
    result = []
    in_string = False
    escaped = False
    for ch in text:
        if escaped:
            result.append(ch)
            escaped = False
        elif ch == "\\" and in_string:
            result.append(ch)
            escaped = True
        elif ch == '"':
            result.append(ch)
            in_string = not in_string
        elif ch in ("\n", "\r", "\t") and in_string:
            result.append("\\n" if ch == "\n" else ("\\r" if ch == "\r" else "\\t"))
        else:
            result.append(ch)
    text = "".join(result)
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    return text


def parse_json_response(text: str) -> Any:
    """
    Safely parse JSON from LLM response.
    Handles markdown code fences and common formatting issues.
    """
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # raw_decode — parses the first complete JSON value and ignores
    # trailing garbage (e.g. extra }}\n]\n}} that some models append after the object)
    try:
        obj, _ = json.JSONDecoder().raw_decode(text)
        return obj
    except json.JSONDecodeError:
        pass

    # repair common issues (unescaped newlines, trailing commas)
    try:
        return json.loads(_repair_json(text))
    except json.JSONDecodeError as e:
        char = e.pos or 0
        snippet_start = max(0, char - 120)
        snippet_end = min(len(text), char + 80)
        snippet = text[snippet_start:snippet_end]
        raise ValueError(
            f"Failed to parse LLM JSON response at char {char} (line {e.lineno}): {e.msg}\n"
            f"  Context: ...{snippet!r}...\n"
            f"  Last 200 chars: {text[-200:]!r}\n"
            f"  Tip: response may be truncated — increase max_output_tokens or shorten evidence spans"
        )
