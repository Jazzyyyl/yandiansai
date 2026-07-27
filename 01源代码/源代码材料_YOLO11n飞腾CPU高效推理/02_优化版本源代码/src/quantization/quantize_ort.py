from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from src.common.image import load_image, nchw_float32_bgr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize ONNX model with ONNX Runtime tools")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["dynamic", "static"], default="dynamic")
    parser.add_argument("--calib-dir", default="datasets/calib")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--op-types", default="", help="Comma-separated operator types, for example Conv,MatMul")
    parser.add_argument("--activation-type", choices=["qint8", "quint8"], default="qint8")
    parser.add_argument("--weight-type", choices=["qint8", "quint8"], default="qint8")
    parser.add_argument("--preprocess", action="store_true", help="Run ORT quant_pre_process before static quantization")
    parser.add_argument("--preprocessed-output", default="", help="Where to write the preprocessed ONNX model")
    parser.add_argument("--skip-optimization", action="store_true")
    parser.add_argument("--skip-onnx-shape", action="store_true")
    parser.add_argument("--skip-symbolic-shape", action="store_true")
    parser.add_argument("--auto-merge", action="store_true")
    return parser.parse_args()


class ImageCalibrationReader:
    def __init__(self, input_name: str, image_dir: str, imgsz: int):
        self.input_name = input_name
        self.paths = []
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            self.paths.extend(Path(image_dir).glob(pattern))
        self.paths = sorted(self.paths)
        self.imgsz = imgsz
        self.index = 0
        if not self.paths:
            raise FileNotFoundError(f"no calibration images found in {image_dir}")

    def get_next(self):
        if self.index >= len(self.paths):
            return None
        p = self.paths[self.index]
        self.index += 1
        image = load_image(p, self.imgsz)
        return {self.input_name: nchw_float32_bgr(image)}


def parse_op_types(text: str) -> Optional[List[str]]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    return values or None


def main() -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_dynamic, quantize_static

    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "dynamic":
        quantize_dynamic(
            model_input=args.input,
            model_output=str(output),
            per_channel=args.per_channel,
            weight_type=QuantType.QInt8,
        )
    else:
        model_input = args.input
        if args.preprocess:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            preprocessed = args.preprocessed_output or str(output.with_name(output.stem + "_preprocessed.onnx"))
            Path(preprocessed).parent.mkdir(parents=True, exist_ok=True)
            quant_pre_process(
                args.input,
                preprocessed,
                skip_optimization=args.skip_optimization,
                skip_onnx_shape=args.skip_onnx_shape,
                skip_symbolic_shape=args.skip_symbolic_shape,
                auto_merge=args.auto_merge,
            )
            model_input = preprocessed

        quant_type = {
            "qint8": QuantType.QInt8,
            "quint8": QuantType.QUInt8,
        }
        sess = ort.InferenceSession(model_input, providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        reader = ImageCalibrationReader(input_name, args.calib_dir, args.imgsz)
        quantize_static(
            model_input=model_input,
            model_output=str(output),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=parse_op_types(args.op_types),
            per_channel=args.per_channel,
            activation_type=quant_type[args.activation_type],
            weight_type=quant_type[args.weight_type],
            extra_options={
                "ActivationSymmetric": args.activation_type == "qint8",
                "WeightSymmetric": args.weight_type == "qint8",
            },
        )
    print(f"quantized model: {output}")


if __name__ == "__main__":
    main()

