from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence


class Layer:
    def __init__(self, raw: str, index: int):
        self.raw = raw
        self.index = index
        self.tokens = raw.split()
        if len(self.tokens) < 4:
            raise ValueError(f"invalid layer line {index}: {raw}")
        self.type = self.tokens[0]
        self.name = self.tokens[1]
        self.bottom_count = int(self.tokens[2])
        self.top_count = int(self.tokens[3])
        self.bottom_start = 4
        self.top_start = 4 + self.bottom_count
        self.param_start = self.top_start + self.top_count

    @property
    def bottoms(self) -> List[str]:
        return self.tokens[self.bottom_start : self.top_start]

    @property
    def tops(self) -> List[str]:
        return self.tokens[self.top_start : self.param_start]

    @tops.setter
    def tops(self, values: Sequence[str]) -> None:
        if len(values) != self.top_count:
            raise ValueError("top count mismatch")
        self.tokens[self.top_start : self.param_start] = list(values)

    @property
    def params(self) -> List[str]:
        return self.tokens[self.param_start :]

    def has_param(self, key: str) -> bool:
        prefix = f"{key}="
        return any(p.startswith(prefix) for p in self.params)

    def set_param(self, key: str, value: str) -> None:
        prefix = f"{key}="
        for i in range(self.param_start, len(self.tokens)):
            if self.tokens[i].startswith(prefix):
                self.tokens[i] = prefix + value
                return
        self.tokens.append(prefix + value)

    def remove_param(self, key: str) -> None:
        prefix = f"{key}="
        self.tokens = self.tokens[: self.param_start] + [p for p in self.params if not p.startswith(prefix)]

    def line(self) -> str:
        return " ".join(self.tokens)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rewrite safe NCNN Conv->Swish chains into fused HardSwish approximation."
    )
    parser.add_argument("--src-param", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.param")
    parser.add_argument("--src-bin", default="models/ncnn/yolo11n_ultralytics_ncnn_model/model.ncnn.bin")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--graph-json", default="results/json/graph_innovation_yolo11n.json")
    parser.add_argument("--topk", default="all", help="all or an integer using graph-json Conv+Swish ranking")
    parser.add_argument("--alpha", type=float, default=0.1666666667, help="HardSwish alpha; PyTorch/TensorFlow uses 1/6")
    parser.add_argument("--beta", type=float, default=0.5, help="HardSwish beta")
    parser.add_argument("--json", default="")
    return parser.parse_args()


def ranked_conv_names(path: Path, topk: str) -> set[str]:
    if topk == "all":
        return set()
    k = int(topk)
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = data.get("conv_swish_pairs", [])
    return {str(p["conv"]) for p in pairs[:k]}


def consumer_counts(layers: Sequence[Layer]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for layer in layers:
        for bottom in layer.bottoms:
            counts[bottom] = counts.get(bottom, 0) + 1
    return counts


def safe_pairs(layers: Sequence[Layer], allowed_convs: set[str]) -> List[Dict[str, Any]]:
    counts = consumer_counts(layers)
    pairs: List[Dict[str, Any]] = []
    for i in range(len(layers) - 1):
        conv = layers[i]
        swish = layers[i + 1]
        if conv.type != "Convolution" or swish.type != "Swish":
            continue
        if allowed_convs and conv.name not in allowed_convs:
            continue
        if conv.top_count != 1 or swish.bottom_count != 1 or swish.top_count != 1:
            continue
        conv_top = conv.tops[0]
        if swish.bottoms[0] != conv_top:
            continue
        if counts.get(conv_top, 0) != 1:
            continue
        if conv.has_param("9"):
            continue
        pairs.append(
            {
                "index": i,
                "conv": conv.name,
                "swish": swish.name,
                "old_top": conv_top,
                "new_top": swish.tops[0],
            }
        )
    return pairs


def rewrite(layers: Sequence[Layer], pairs: Sequence[Dict[str, Any]], alpha: float, beta: float) -> List[Layer]:
    pair_by_index = {int(p["index"]): p for p in pairs}
    skip = {int(p["index"]) + 1 for p in pairs}
    out: List[Layer] = []
    # NCNN text ParamDict reads each array element into a 16-byte buffer.
    # Keep the float literals short enough for `%15[^,\n ]`.
    param_array = f"2,{alpha:.6g},{beta:.6g}"
    for i, layer in enumerate(layers):
        if i in skip:
            continue
        if i in pair_by_index:
            pair = pair_by_index[i]
            layer.tops = [str(pair["new_top"])]
            layer.set_param("9", "6")
            layer.remove_param("10")
            layer.set_param("-23310", param_array)
        out.append(layer)
    return out


def blob_count(layers: Sequence[Layer]) -> int:
    tops = set()
    for layer in layers:
        tops.update(layer.tops)
    return len(tops)


def main() -> None:
    args = parse_args()
    src_param = Path(args.src_param)
    src_bin = Path(args.src_bin)
    out_dir = Path(args.out_dir)
    out_json = Path(args.json) if args.json else out_dir / "rewrite_report.json"

    lines = src_param.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"invalid ncnn param: {src_param}")
    magic = lines[0]
    header = lines[1].split()
    layers = [Layer(line, i) for i, line in enumerate(lines[2:]) if line.strip()]

    allowed = ranked_conv_names(Path(args.graph_json), args.topk)
    pairs = safe_pairs(layers, allowed)
    rewritten = rewrite(layers, pairs, args.alpha, args.beta)

    header[0] = str(len(rewritten))
    header[1] = str(blob_count(rewritten))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_param = out_dir / "model.ncnn.param"
    out_bin = out_dir / "model.ncnn.bin"
    out_param.write_text("\n".join([magic, " ".join(header)] + [layer.line() for layer in rewritten]) + "\n", encoding="utf-8")
    shutil.copy2(src_bin, out_bin)
    for aux_name in ("metadata.yaml", "model_ncnn.py"):
        aux_path = src_param.parent / aux_name
        if aux_path.exists():
            shutil.copy2(aux_path, out_dir / aux_name)

    report = {
        "timestamp": time.strftime("%F %T"),
        "src_param": str(src_param),
        "src_bin": str(src_bin),
        "out_dir": str(out_dir),
        "out_param": str(out_param),
        "out_bin": str(out_bin),
        "topk": args.topk,
        "fused_count": len(pairs),
        "pairs": pairs,
        "layer_count_before": len(layers),
        "layer_count_after": len(rewritten),
        "blob_count_after": int(header[1]),
        "activation_type": 6,
        "activation": "HardSwish",
        "activation_params": {"alpha": args.alpha, "beta": args.beta},
        "activation_params_param_key": "-23310",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"out param: {out_param}")
    print(f"out bin: {out_bin}")
    print(f"fused pairs: {len(pairs)}")
    print(f"report: {out_json}")


if __name__ == "__main__":
    main()

