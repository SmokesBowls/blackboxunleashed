import json, re

def _fallback_parse(text: str):
    gid = "graph_unnamed"
    m = re.search(r'ZW-IR\s+id="([^"]+)"', text)
    if m: gid = m.group(1)

    def grab_list(key):
        m = re.search(rf'{key}\s*=\s*\[(.*?)\]\s*', text, re.S)
        if not m: return []
        raw = m.group(1)
        # Quote keys and dtype literals
        raw = re.sub(r'(\w+)\s*:', r'"\1":', raw)
        raw = raw.replace("f32", '"f32"')
        raw = raw.replace("'", '"')
        raw = '[' + raw + ']'
        raw = re.sub(r',\s*([\]}])', r'\1', raw)  # strip trailing commas
        return json.loads(raw)

    return {
        "id": gid,
        "inputs": grab_list("inputs"),
        "params": grab_list("params"),
        "ops": grab_list("ops"),
    }

def parse_zw_ir(text: str):
    t = text.strip()
    try:
        return json.loads(t)  # JSON path (preferred)
    except Exception:
        return _fallback_parse(t)  # permissive legacy path
