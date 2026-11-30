"""Install the Trace-Probe collector as content scripts owned by Side-by-Side AI."""
import argparse
import json
import re
from pathlib import Path

EXTENSION = Path(__file__).resolve().parents[1] / "extension"
BUNDLE = "trace-probe"


def install(destination: Path, trace_id: str) -> None:
    trace_manifest = json.loads((EXTENSION / "manifest.json").read_text())
    side_ids = trace_manifest["externally_connectable"]["ids"]
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("name") != "Side-by-Side AI":
        raise ValueError("Expected the Side-by-Side AI extension directory")

    declarations = []
    sources = {}
    gate = (
        "  const ancestors = location.ancestorOrigins;\n"
        "  if (!ancestors.length || !"
        + json.dumps(["chrome-extension://" + site_id for site_id in side_ids])
        + ".includes(ancestors[ancestors.length - 1])) return;\n"
    )
    for script in trace_manifest["content_scripts"]:
        declaration = {**script, "js": [f"{BUNDLE}/{name}" for name in script["js"]]}
        declarations.append(declaration)
        for name in script["js"]:
            source = (EXTENSION / name).read_text()
            if name == "bridge.js":
                source = source.replace("chrome.runtime.sendMessage({", f"chrome.runtime.sendMessage({json.dumps(trace_id)}, {{")
            sources[name] = '(function() {\n  "use strict";\n' + gate + source + "\n})();\n"

    old_declarations = manifest.get("content_scripts", [])
    manifest["content_scripts"] = [
        entry for entry in old_declarations
        if not any(name.startswith(BUNDLE + "/") for name in entry.get("js", []))
    ] + declarations
    bundle_path = destination / BUNDLE
    bundle_path.mkdir(exist_ok=True)
    for name, source in sources.items():
        (bundle_path / name).write_text(source)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("trace_extension_id")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-p]{32}", args.trace_extension_id):
        parser.error("Invalid Trace-Probe Chrome extension ID")
    install(args.destination, args.trace_extension_id)


if __name__ == "__main__":
    main()
