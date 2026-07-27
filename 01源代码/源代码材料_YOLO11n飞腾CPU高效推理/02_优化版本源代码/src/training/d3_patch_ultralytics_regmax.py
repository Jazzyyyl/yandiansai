from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patch Ultralytics Detect.reg_max to read YOLO_DFL_REG_MAX")
    parser.add_argument("--json", default="results/json/d3_ultralytics_regmax_patch.json")
    parser.add_argument("--restore", action="store_true")
    return parser.parse_args()


def ultralytics_root() -> Path:
    spec = importlib.util.find_spec("ultralytics")
    if not spec or not spec.submodule_search_locations:
        raise ModuleNotFoundError("ultralytics")
    return Path(list(spec.submodule_search_locations)[0]).resolve()


def head_py() -> Path:
    path = ultralytics_root() / "nn/modules/head.py"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def clear_pycache(path: Path) -> None:
    pycache = path.parent / "__pycache__"
    if pycache.exists():
        for item in pycache.glob("head*.pyc"):
            item.unlink(missing_ok=True)


def patch() -> Dict[str, Any]:
    path = head_py()
    backup = path.with_suffix(path.suffix + ".d3_regmax.bak")
    text = path.read_text(encoding="utf-8")
    target = 'self.reg_max = int(__import__("os").environ.get("YOLO_DFL_REG_MAX", "16"))'
    if target in text:
        status = "already_patched"
    else:
        needle = "self.reg_max = 16  # DFL channels"
        if needle not in text:
            raise RuntimeError(f"expected reg_max needle not found in {path}")
        if not backup.exists():
            backup.write_text(text, encoding="utf-8")
        text = text.replace(
            needle,
            target + "  # DFL channels; D3 env-configurable patch",
            1,
        )
        path.write_text(text, encoding="utf-8")
        clear_pycache(path)
        status = "patched"
    return {
        "status": status,
        "head_py": str(path),
        "backup": str(backup),
        "patched_expression": target,
    }


def restore() -> Dict[str, Any]:
    path = head_py()
    backup = path.with_suffix(path.suffix + ".d3_regmax.bak")
    if not backup.exists():
        return {"status": "backup_missing", "head_py": str(path), "backup": str(backup)}
    path.write_text(backup.read_text(encoding="utf-8"), encoding="utf-8")
    clear_pycache(path)
    return {"status": "restored", "head_py": str(path), "backup": str(backup)}


def main() -> None:
    args = parse_args()
    result = restore() if args.restore else patch()
    result["timestamp"] = time.strftime("%F %T")
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

