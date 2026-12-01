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

    observer = Path(__file__).with_name("side_by_side_reply_observer.js").read_text()
    observer = observer.replace("ALLOWED_PARENT_ORIGINS", json.dumps([
        "chrome-extension://" + site_id for site_id in side_ids
    ])).replace("TRACE_EXTENSION_ID", json.dumps(trace_id))
    declaration = {
        "matches": trace_manifest["content_scripts"][0]["matches"],
        "js": [f"{BUNDLE}/reply_observer.js"],
        "run_at": "document_idle",
        "all_frames": True,
        "world": "ISOLATED",
    }

    old_declarations = manifest.get("content_scripts", [])
    manifest["content_scripts"] = [
        entry for entry in old_declarations
        if not any(name.startswith(BUNDLE + "/") for name in entry.get("js", []))
    ] + [declaration]
    bundle_path = destination / BUNDLE
    bundle_path.mkdir(exist_ok=True)
    (bundle_path / "reply_observer.js").write_text(observer)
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
