from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create D3 YOLO11 architecture variant YAML files")
    parser.add_argument("--source-yaml", default="", help="Optional source yolo11.yaml. Defaults to Ultralytics package YAML.")
    parser.add_argument("--out-dir", default="models/arch/d3")
    parser.add_argument("--json", default="results/json/d3_arch_variants_manifest.json")
    parser.add_argument("--md", default="docs/report/d3_arch_variants.md")
    return parser.parse_args()


def find_source_yaml(raw: str) -> Path:
    if raw:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    import ultralytics

    root = Path(ultralytics.__file__).resolve().parent
    path = root / "cfg/models/11/yolo11.yaml"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def replace_once(text: str, old: str, new: str) -> str:
    if old not in text:
        raise ValueError(f"pattern not found: {old}")
    return text.replace(old, new, 1)


def make_width_variant(base: str, width: float) -> str:
    return replace_once(base, "n: [0.50, 0.25, 1024]", f"n: [0.50, {width:.2f}, 1024]")


def add_explicit_scale(base: str) -> str:
    if "\nscale:" in base:
        return base
    return replace_once(base, "nc: 80 # number of classes", "nc: 80 # number of classes\nscale: n # D3 explicit nano scale")


def make_head_slim(base: str) -> str:
    text = base
    text = replace_once(text, "- [-1, 2, C3k2, [512, False]] # 13", "- [-1, 2, C3k2, [384, False]] # 13 D3 head slim")
    text = replace_once(text, "- [-1, 2, C3k2, [256, False]] # 16 (P3/8-small)", "- [-1, 2, C3k2, [192, False]] # 16 (P3/8-small) D3 head slim")
    text = replace_once(text, "- [-1, 1, Conv, [256, 3, 2]]", "- [-1, 1, Conv, [192, 3, 2]] # D3 head slim")
    text = replace_once(text, "- [-1, 2, C3k2, [512, False]] # 19 (P4/16-medium)", "- [-1, 2, C3k2, [384, False]] # 19 (P4/16-medium) D3 head slim")
    text = replace_once(text, "- [-1, 1, Conv, [512, 3, 2]]", "- [-1, 1, Conv, [384, 3, 2]] # D3 head slim")
    text = replace_once(text, "- [-1, 2, C3k2, [1024, True]] # 22 (P5/32-large)", "- [-1, 2, C3k2, [768, True]] # 22 (P5/32-large) D3 head slim")
    return text


def make_p3_safe_slim(base: str) -> str:
    text = base
    text = replace_once(text, "- [-1, 2, C3k2, [512, False]] # 13", "- [-1, 2, C3k2, [384, False]] # 13 D3 P3-safe slim")
    # Keep P3/8-small head width unchanged to protect small-object AP.
    text = replace_once(text, "- [-1, 1, Conv, [256, 3, 2]]", "- [-1, 1, Conv, [224, 3, 2]] # D3 P3-safe slim")
    text = replace_once(text, "- [-1, 2, C3k2, [512, False]] # 19 (P4/16-medium)", "- [-1, 2, C3k2, [384, False]] # 19 (P4/16-medium) D3 P3-safe slim")
    text = replace_once(text, "- [-1, 1, Conv, [512, 3, 2]]", "- [-1, 1, Conv, [384, 3, 2]] # D3 P3-safe slim")
    text = replace_once(text, "- [-1, 2, C3k2, [1024, True]] # 22 (P5/32-large)", "- [-1, 2, C3k2, [768, True]] # 22 (P5/32-large) D3 P3-safe slim")
    return text


def make_c2psa_lite(base: str) -> str:
    return replace_once(base, "- [-1, 2, C2PSA, [1024]] # 10", "- [-1, 1, C3k2, [1024, True]] # 10 D3 C2PSA-lite train-time replacement")


def variant_specs(base: str) -> List[Dict[str, Any]]:
    base = add_explicit_scale(base)
    return [
        {
            "name": "d3_yolo11n_width022",
            "kind": "structured_slimming_proxy",
            "training_role": "proxy latency and possible distillation candidate",
            "yaml_text": make_width_variant(base, 0.22),
            "expected": "global channel reduction; verify NCNN packing impact",
        },
        {
            "name": "d3_yolo11n_width020",
            "kind": "structured_slimming_proxy",
            "training_role": "aggressive proxy, likely accuracy-risky",
            "yaml_text": make_width_variant(base, 0.20),
            "expected": "lower bound speed potential before pruning/distillation",
        },
        {
            "name": "d3_yolo11n_head_slim",
            "kind": "head_neck_layout_redesign",
            "training_role": "candidate for trained recovery",
            "yaml_text": make_head_slim(base),
            "expected": "reduce head/neck concat and convolution channel pressure",
        },
        {
            "name": "d3_yolo11n_p3_safe_slim",
            "kind": "head_neck_layout_redesign",
            "training_role": "small-object safer candidate",
            "yaml_text": make_p3_safe_slim(base),
            "expected": "protect P3 while reducing P4/P5 neck/head cost",
        },
        {
            "name": "d3_yolo11n_c2psa_lite",
            "kind": "trained_block_replacement_backup",
            "training_role": "backup branch only",
            "yaml_text": make_c2psa_lite(base),
            "expected": "replace attention-like block with local trainable block",
        },
    ]


def write_md(path: Path, manifest: Dict[str, Any]) -> None:
    lines = [
        "# D3 Architecture Variants",
        "",
        f"Updated: {manifest['timestamp']}",
        "",
        f"- Source YAML: `{manifest['source_yaml']}`",
        "",
        "## Generated Variants",
        "",
        "| Variant | Kind | Training Role | Expected Use | YAML |",
        "|---|---|---|---|---|",
    ]
    for item in manifest["variants"]:
        lines.append(
            f"| `{item['name']}` | `{item['kind']}` | {item['training_role']} | {item['expected']} | `{item['yaml']}` |"
        )
    lines.extend(
        [
            "",
            "## Deferred Variant",
            "",
            "- `d3_reg8/reg4/regfree` is not YAML-only in Ultralytics 8.3.0 because `Detect.reg_max` is hardcoded in `ultralytics/nn/modules/head.py`.",
            "- DFL-light variants require a scoped Detect-source patch or a custom module before export/training.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    source = find_source_yaml(args.source_yaml)
    base = source.read_text(encoding="utf-8")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = []
    for spec in variant_specs(base):
        yaml_path = out_dir / f"{spec['name']}.yaml"
        yaml_path.write_text(spec.pop("yaml_text"), encoding="utf-8")
        variants.append({**spec, "yaml": str(yaml_path)})

    manifest = {
        "timestamp": time.strftime("%F %T"),
        "source_yaml": str(source),
        "variants": variants,
        "deferred": [
            {
                "name": "d3_reg8_reg4_regfree",
                "reason": "Ultralytics Detect.reg_max is hardcoded to 16 in version 8.3.0; requires scoped source patch.",
            }
        ],
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_md(Path(args.md), manifest)
    print(f"d3 arch manifest json: {args.json}")
    print(f"d3 arch manifest md: {args.md}")
    print(f"variants: {len(variants)}")


if __name__ == "__main__":
    main()

