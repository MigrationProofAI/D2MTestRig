"""SAP tools as PLAIN CALLABLES for the rig -- no MCP server, no ADK. We import the proven OData
readers/writers from mcp_server/sap.py (they're decorated with @mcp.tool() but FastMCP returns the
original function, so they import as ordinary callables) and expose the JSON schemas the model needs.

Add a tool by registering it in TOOLS: name -> (callable, openai-tool-spec)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "mcp_server"))
from sap import (get_material, search_materials, create_material, update_material,   # noqa: E402
                 build_material_payload, list_allowed_values, find_field)
from genesis import run_genesis            # noqa: E402  -- the Design2Make orchestration (parent->components->PIR/cost->BOM->routing)
from make import (get_bom, add_bom_component, remove_bom_component, create_bom)  # noqa: E402  -- post-genesis BOM edits
from planning_client import create_demand, run_mrp   # noqa: E402  -- SSE bridge to the NWRFC planning server (:8001)
from serper import google_search           # noqa: E402  -- web search for prices / specs


def _spec(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


# --- skill tools (Step 3): progressive disclosure. The registry is set per-session by the loop/gate ---
_SKILL_REG = None


def set_skill_registry(reg):
    global _SKILL_REG
    _SKILL_REG = reg


def _load_skill(name):
    return _SKILL_REG.load_body(name) if _SKILL_REG else "ERROR: no skill registry set"


def _run_skill_script(name, script, args=None):
    return _SKILL_REG.run_script(name, script, args) if _SKILL_REG else "ERROR: no skill registry set"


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

    "search_materials": (search_materials, _spec(
        "search_materials", "Find a material's NUMBER (and details) by attributes — use description= for a "
        "name like 'ASUS ROG Gaming Laptop', product= for a code-like number. The smart entry point for "
        "resolving a name to its material number before a BOM/update.",
        {"product": {"type": "string", "description": "material number, full or partial (code-like)"},
         "description": {"type": "string", "description": "free-text in the material description"},
         "product_type": {"type": "string"}, "plant": {"type": "string"}, "top": {"type": "integer"}}, [])),

    "update_material": (update_material, _spec(
        "update_material", "Change fields on an EXISTING material (PATCH). Use THIS — not create_material — "
        "to set or correct a field (e.g. CountryOfOrigin, ProductGroup) on a material that already exists. "
        "create_material is ONLY for brand-new materials; calling it on an existing one fails or duplicates. "
        "confirm=false PREVIEWS (no write); confirm=true COMMITS.",
        {"material_id": {"type": "string", "description": "the existing material number"},
         "fields": {"type": "object", "description": "{ExactODataFieldName: new_value}, e.g. {\"CountryOfOrigin\":\"US\"}"},
         "confirm": {"type": "boolean"}}, ["material_id", "fields"])),

    "list_allowed_values": (list_allowed_values, _spec(
        "list_allowed_values", "List the valid coded values for a field (the live codebook).",
        {"field": {"type": "string"}}, ["field"])),

    "find_field": (find_field, _spec(
        "find_field", "Resolve a user's term to the exact OData field name from live $metadata.",
        {"term": {"type": "string"}}, ["term"])),

    "run_genesis": (run_genesis, _spec(
        "run_genesis", "Design2Make: create a whole assembly's master data from a spec (parent FERT -> "
        "components -> PIR/cost for bought -> BOM -> routing -> production version). confirm=false "
        "PREVIEWS the plan (no writes); confirm=true COMMITS. Build the spec from the image; do NOT "
        "call the individual create tools -- run_genesis owns the whole write chain.",
        {"spec": {"type": "object", "description": "{parent:{description,type}, components:[{name,description,"
                  "type(HAWA/HALB/FERT),role(bought/made),vendor,price,quantity}], routing?:[{operation,text,work_center}]}"},
         "confirm": {"type": "boolean"}}, ["spec"])),

    "get_bom": (get_bom, _spec(
        "get_bom", "READ an existing Bill of Material — the parent's components and quantities.",
        {"material": {"type": "string", "description": "the parent/assembly material"},
         "plant": {"type": "string"}, "alternative": {"type": "string"}}, ["material"])),

    "add_bom_component": (add_bom_component, _spec(
        "add_bom_component", "Add ONE component to an EXISTING BOM alternative (finds the BOM, picks the "
        "next free item number, POSTs the item). Use this to add a part to a parent's BOM. "
        "confirm=false PREVIEWS; confirm=true COMMITS.",
        {"material": {"type": "string", "description": "the parent material whose BOM to edit"},
         "plant": {"type": "string"}, "component": {"type": "string", "description": "the component material to add"},
         "alternative": {"type": "string"}, "quantity": {"type": "number"}, "unit": {"type": "string"},
         "confirm": {"type": "boolean"}}, ["material", "plant", "component"])),

    "remove_bom_component": (remove_bom_component, _spec(
        "remove_bom_component", "Remove a component from an EXISTING BOM alternative by component number. "
        "confirm=false PREVIEWS; confirm=true COMMITS.",
        {"material": {"type": "string"}, "plant": {"type": "string"}, "component": {"type": "string"},
         "alternative": {"type": "string"}, "confirm": {"type": "boolean"}}, ["material", "plant", "component"])),

    "create_bom": (create_bom, _spec(
        "create_bom", "Create a NEW Bill of Material (parent + its components). Use add_bom_component to "
        "extend an existing BOM instead. confirm=false PREVIEWS; confirm=true COMMITS.",
        {"material": {"type": "string"}, "plant": {"type": "string"},
         "components": {"type": "array", "items": {"type": "object"},
                        "description": "[{component, quantity, unit?, item_category?}]"},
         "confirm": {"type": "boolean"}}, ["material", "plant", "components"])),

    "create_demand": (create_demand, _spec(
        "create_demand", "Create sales-order DEMAND for a finished good (each call adds a new order, so "
        "demand accumulates). Runs on the remote NWRFC planning server. confirm=false PREVIEWS; "
        "confirm=true COMMITS. If it returns an ERROR about reaching the server, the demand did NOT run — "
        "say so; never claim success.",
        {"material": {"type": "string", "description": "the finished-good material number"},
         "plant": {"type": "string"}, "quantity": {"type": "string"},
         "customer": {"type": "string", "description": "sold-to, default USCU_S03"},
         "confirm": {"type": "boolean"}}, ["material"])),

    "run_mrp": (run_mrp, _spec(
        "run_mrp", "Run MRP for a material and return the planned cascade (planned orders + purchase reqs "
        "per BOM level). multi_level=true plans the whole BOM (MD02); false = header only (MD03). Runs on "
        "the remote NWRFC planning server. confirm=false PREVIEWS; confirm=true COMMITS. An ERROR about "
        "reaching the server means MRP did NOT run — say so; never claim success.",
        {"material": {"type": "string"}, "plant": {"type": "string"},
         "multi_level": {"type": "boolean"},
         "planning_mode": {"type": "string", "description": "'1'=adapt (normal), '3'=delete & recreate (demo)"},
         "confirm": {"type": "boolean"}}, ["material"])),

    "google_search": (google_search, _spec(
        "google_search", "Web search for prices, specs, weights, dimensions (e.g. 'ASUS ROG 16GB DDR5 price').",
        {"query": {"type": "string"}}, ["query"])),

    "load_skill": (_load_skill, _spec(
        "load_skill", "Load a skill's full instructions (its SKILL.md body) ONLY when that skill applies "
        "(see the AVAILABLE SKILLS index in the system prompt). The body is not in context until you call this.",
        {"name": {"type": "string"}}, ["name"])),

    "run_skill_script": (_run_skill_script, _spec(
        "run_skill_script", "Execute a skill's script and return ONLY its output (run, don't read -- the "
        "script source never enters context).",
        {"name": {"type": "string"}, "script": {"type": "string"},
         "args": {"type": "array", "items": {"type": "string"}}}, ["name", "script"])),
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
