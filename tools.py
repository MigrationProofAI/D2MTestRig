"""SAP tools as PLAIN CALLABLES for the rig -- no MCP server, no ADK. We import the proven OData
readers/writers from mcp_server/sap.py (they're decorated with @mcp.tool() but FastMCP returns the
original function, so they import as ordinary callables) and expose the JSON schemas the model needs.

Add a tool by registering it in TOOLS: name -> (callable, openai-tool-spec)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "mcp_server"))
from sap import (get_material, create_material, build_material_payload,   # noqa: E402
                 list_allowed_values, find_field)


def _spec(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


# name -> (callable, OpenAI tool spec). The substance kept from D2M; the ceremony (MCP/ADK) dropped.
TOOLS = {
    "get_material": (get_material, _spec(
        "get_material", "Read a material/product master by ID from SAP S/4HANA.",
        {"material_id": {"type": "string", "description": "exact material number"},
         "full": {"type": "boolean", "description": "true = all header fields"}}, ["material_id"])),

    "build_material_payload": (build_material_payload, _spec(
        "build_material_payload",
        "Assemble a verified create payload (returns {fields}). Smart defaults baked in; pass plant for a plant view.",
        {"description": {"type": "string"}, "product_type": {"type": "string", "description": "ROH|HAWA|HALB|FERT"},
         "base_unit": {"type": "string"}, "product_group": {"type": "string"},
         "plant": {"type": "string"}, "sales_org": {"type": "string"}},
        ["description", "product_type", "base_unit", "product_group"])),

    "create_material": (create_material, _spec(
        "create_material", "Create a material in SAP. confirm=false PREVIEWS (no write); confirm=true COMMITS.",
        {"fields": {"type": "object", "description": "the deep-insert fields, e.g. from build_material_payload"},
         "confirm": {"type": "boolean"}}, ["fields"])),

    "list_allowed_values": (list_allowed_values, _spec(
        "list_allowed_values", "List the valid coded values for a field (the live codebook).",
        {"field": {"type": "string"}}, ["field"])),

    "find_field": (find_field, _spec(
        "find_field", "Resolve a user's term to the exact OData field name from live $metadata.",
        {"term": {"type": "string"}}, ["term"])),
}

TOOL_SPECS = [spec for _, spec in TOOLS.values()]


def dispatch(name: str, args: dict) -> str:
    """Call a registered tool by name. Returns its string result (errors are returned, not raised,
    so the loop can show the model what went wrong and recover)."""
    entry = TOOLS.get(name)
    if entry is None:
        return f"ERROR: unknown tool '{name}'"
    fn, _ = entry
    try:
        out = fn(**(args or {}))
        return out if isinstance(out, str) else str(out)
    except Exception as e:
        return f"ERROR calling {name}: {type(e).__name__}: {e}"
