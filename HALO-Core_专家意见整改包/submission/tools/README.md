# ncnn CPU Path

P7 uses ncnn as the C++ CPU-only deployment branch. The scripts in `scripts/`
expect ncnn command-line tools to be either on `PATH` or under `NCNN_BIN_DIR`.

Required tools:

- `onnx2ncnn`
- `ncnnoptimize`
- `benchncnn` for the optional synthetic layer benchmark

Typical flow:

```bash
cd ~/phytium_vision_turbo
bash scripts/11_convert_ncnn.sh \
  --onnx models/onnx/legacy_small_model_640.onnx \
  --out-prefix models/ncnn/legacy_small_model_640

bash scripts/12_benchmark_ncnn.sh \
  --param models/ncnn/legacy_small_model_640.opt.param \
  --bin models/ncnn/legacy_small_model_640.opt.bin \
  --threads 8 \
  --loops 20
```

