"""The MODEL SEAM -- the one place that knows the provider. Swap OpenAI / Anthropic / GenAI-Hub here
and nothing else in the rig changes. The whole rig calls `model_complete()` (the loop) or
`summarize()` (Step 2). Default: OpenAI chat-completions with tool calling."""
import os
from openai import OpenAI

_client = None


def _oai() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()                     # reads OPENAI_API_KEY from the env
    return _client


MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")          # the main loop (cheap, tool-calling)
SUMMARY_MODEL = os.getenv("RIG_SUMMARY_MODEL", "gpt-4o")  # Step 2: a STRONGER model for summaries
GENESIS_MODEL = os.getenv("RIG_GENESIS_MODEL", "gpt-4o")  # genesis is vision + multi-tool orchestration --
                                                          # gpt-4o-mini asks instead of acting; needs gpt-4o


def model_complete(messages, tools=None, model=None, temperature=0.2):
    """One model call. messages: OpenAI-format list. tools: OpenAI tool specs (or None).
    Returns the assistant message object (.content, .tool_calls)."""
    kwargs = {"model": model or MODEL, "messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    return _oai().chat.completions.create(**kwargs).choices[0].message


def summarize(system, text, model=None):
    """A plain (no-tools) completion -- used by the tiered-memory summariser in Step 2."""
    msg = model_complete([{"role": "system", "content": system}, {"role": "user", "content": text}],
                         model=model or SUMMARY_MODEL, temperature=0)
    return msg.content or ""
