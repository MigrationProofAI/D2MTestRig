"""The HAND-ROLLED agent loop -- no ADK, no framework. The whole spine is here: model call -> tool
dispatch -> repeat until the model stops calling tools (or max_steps). A failure here is OURS, and
therefore fixable -- that is the entire point of the clean room.

    run_agent(system_instruction, user_input, history) -> (final_text, messages)

`messages` is the full OpenAI-format transcript so a caller can continue the conversation (and so
Step 2's tiered memory can compact it)."""
import json

from model_client import model_complete
from tools import TOOL_SPECS, dispatch


def run_agent(system_instruction, user_input, history=None, tools=True, max_steps=8, verbose=True):
    """Run one turn to completion. history: prior messages to continue a conversation."""
    messages = list(history or [])
    if system_instruction and not (messages and messages[0].get("role") == "system"):
        messages.insert(0, {"role": "system", "content": system_instruction})
    if user_input is not None:
        messages.append({"role": "user", "content": user_input})

    specs = TOOL_SPECS if tools else None
    for _ in range(max_steps):
        msg = model_complete(messages, tools=specs)
        assistant = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls]
        messages.append(assistant)

        if not msg.tool_calls:                       # no tools requested -> the turn is done
            return (msg.content or ""), messages

        for tc in msg.tool_calls:                    # dispatch each tool call, append the result
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if verbose:
                print(f"   -> {name}({json.dumps(args)[:120]})")
            result = dispatch(name, args)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)[:8000]})

    return "(max steps reached without a final answer)", messages


def run_turn(memory, user_input, image=None, mime="image/png", tools=True, max_steps=8, verbose=True,
             steps=None):
    """A MEMORY-AWARE turn (Step 2): add the user message (blobs evicted to disk), compact on the token
    budget, then run the loop against the COMPACTED context. Returns the final text; the transcript
    lives in `memory`. If `steps` is a list, tool_call/tool_result records are appended for the UI."""
    memory.add_user(user_input, image=image, mime=mime)
    memory.maybe_compact()                          # token-budget compaction BEFORE the model sees it
    specs = TOOL_SPECS if tools else None
    for _ in range(max_steps):
        msg = model_complete(memory.context(), tools=specs)
        assistant = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls]
        memory.add_assistant(assistant)
        if not msg.tool_calls:
            return msg.content or ""
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if verbose:
                print(f"   -> {name}({json.dumps(args)[:120]})")
            if steps is not None:
                steps.append({"author": "agent", "kind": "tool_call", "tool": name, "args": args})
            result = dispatch(name, args)
            memory.add_tool(tc.id, result)
            if steps is not None:
                steps.append({"author": "agent", "kind": "tool_result", "tool": name, "result": str(result)[:1500]})
    return "(max steps reached)"
