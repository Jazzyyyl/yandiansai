# HALO-Core 最终复现 README（飞腾 D3000）

本 README 是评审入口。以下命令默认当前目录就是 `submission/`；它优先于早期说明文件，统一最终模型、测速边界、准确率和收益归属。

## 1. 提交物

| 内容 | 位置 | 完整性标识 |
|---|---|---|
| 完整训练/导出/验证源码与历史实验 | `../../HALO-Core_最终复现包/HC-FINAL-REPRO-R2.tar.gz` | SHA-256 `5c6605eea6eeedef3c8d436497682a5394dcf533140b68fce5e36fae08f3639b` |
| 最终 PyTorch/NCNN 模型 | `models/` | 见下表；已在本目录内自包含 |
| HC44 累计 NCNN 补丁和运行开关 | `patches/` | 补丁 SHA-256 `cc47786d41ffa67e5a1cd9fe2c273ce5b09cc99016b50adec0a9e681b261ea5e` |
| 最终尾部、转换、验证和 NCNN 工具源码 | `deploy/`、`src/`、`tools/` | 可直接审计；完整历史仍在复现压缩包 |
| 专家整改协议、脚本和正式结果 | `../protocols/`、`../scripts/`、`../results/` | 各目录含 SHA-256 清单 |
| 完整实验台账 | `../../HALO-Core_最终复现包/optimization_ledger_R3.csv` | KEEP/DROP/FAIL/INVALID 均保留 |

最终速度与准确率只绑定以下同一 NCNN 模型：

| 文件 | SHA-256 |
|---|---|
| `halo_packed_raw.torchscript` | `674478d046e93825c12b41ffd3e0626af0e86a0e84be75acc1a2499ec07586d4` |
| `halo_packed_raw.ncnn.param` | `7903337287c8c114795149c42f133f8c0dd23c052bffa528e30059416f3cdafb` |
| `halo_packed_raw.ncnn.bin` | `e8357bdfb16bd8561a4b3f274c9d8ac2838b3c96f2ebcaf9c0275b060fab38fa` |

## 2. 实测环境

- CPU：Phytium D3000 EN8-C，8 核，AArch64，CPU 0–7；governor=`performance`。
- 缓存：每核 L1D/L1I 64 KiB，L2 512 KiB；系统报告 L3 4 MiB、L4 8 MiB，cache line 64 B。
- OS：Kylin V10 SP1；kernel `5.4.18-116-generic`。
- 编译器：Kylin GCC/G++ 9.3.0，CMake 3.16.3。
- NCNN：commit `56775de50990ab7f16627efdcf5529b49541206f`（20240410 基线）；Release、OpenMP、ARM82、DOT、BF16、INT8 开启，Vulkan 关闭。
- Python 准确率环境：Python 3.8.10、NumPy 1.24.4、OpenCV 4.13.0、ncnn Python 1.0.20260526。
- 横向环境：ONNX Runtime 1.16.3、PyTorch 2.1.2；正确 640 TorchScript 由同一 checkpoint 用 Ultralytics 8.3.0 / PyTorch 2.4.1 导出。

所有正式 CPU 命令使用：

```bash
export OMP_DYNAMIC=FALSE
export OMP_NUM_THREADS=8
export OMP_WAIT_POLICY=PASSIVE
taskset -c 0-7 <command>
```

## 3. 解包与哈希检查

```bash
sha256sum models/halo_packed_raw.torchscript \
  models/halo_packed_raw.ncnn.param models/halo_packed_raw.ncnn.bin
sha256sum ../../HALO-Core_最终复现包/HC-FINAL-REPRO-R2.tar.gz
mkdir -p halo_repro
tar -xzf ../../HALO-Core_最终复现包/HC-FINAL-REPRO-R2.tar.gz -C halo_repro
```

不得用 HC-CV12/32 的 `256b1502…` 权重代替上述最终模型；该分支只用于二级卷积机制实验。

## 4. 编译 stock NCNN

```bash
git clone https://github.com/Tencent/ncnn.git ncnn_stock
git -C ncnn_stock checkout 56775de50990ab7f16627efdcf5529b49541206f
cmake -S ncnn_stock -B ncnn_stock/build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=OFF -DNCNN_OPENMP=ON \
  -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON \
  -DNCNN_BF16=ON -DNCNN_INT8=ON \
  -DNCNN_BUILD_TOOLS=ON -DNCNN_BUILD_BENCHMARK=ON \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF
cmake --build ncnn_stock/build-cpu -j8
```

编译本项目 NCNN 工具：

```bash
export HALO_NCNN_ROOT="$PWD/ncnn_stock"
export HALO_NCNN_BUILD="$HALO_NCNN_ROOT/build-cpu"
NCNN_ROOT="$HALO_NCNN_ROOT" NCNN_BUILD_DIR="$HALO_NCNN_BUILD" \
  cmake -S tools -B build/halo_stock -DPHYT_FAST_MATH=ON
cmake --build build/halo_stock -j8
```

## 5. 编译 HALO 累计运行时

从同一 clean commit 创建副本并应用唯一累计补丁：

```bash
git clone ncnn_stock ncnn_halo
git -C ncnn_halo checkout 56775de50990ab7f16627efdcf5529b49541206f
git -C ncnn_halo apply --check ../patches/HC-CV44-CUMULATIVE-SOURCE-R1.patch
git -C ncnn_halo apply ../patches/HC-CV44-CUMULATIVE-SOURCE-R1.patch
cmake -S ncnn_halo -B ncnn_halo/build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_VULKAN=OFF -DNCNN_OPENMP=ON \
  -DNCNN_ARM82=ON -DNCNN_ARM82DOT=ON \
  -DNCNN_BF16=ON -DNCNN_INT8=ON \
  -DNCNN_BUILD_TOOLS=ON -DNCNN_BUILD_BENCHMARK=ON \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF
cmake --build ncnn_halo/build-cpu -j8
```

编译最终精确 D4 检测级 runner：

```bash
mkdir -p build/final
c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
  -I ncnn_halo/src -I ncnn_halo/build-cpu/src \
  deploy/phytium/halo_tail_benchmark.cpp \
  -o build/final/halo_tail_benchmark \
  ncnn_halo/build-cpu/src/libncnn.a -lpthread -lgomp
c++ -O3 -DNDEBUG -Wall -Wextra -ffast-math -fopenmp -std=gnu++17 \
  -I ncnn_stock/src -I ncnn_stock/build-cpu/src \
  deploy/phytium/halo_tail_benchmark.cpp \
  -o build/final/halo_tail_benchmark_stock \
  ncnn_stock/build-cpu/src/libncnn.a -lpthread -lgomp
```

启用最终两个形状守卫内核：

```bash
export HC_CV39_CONV7_SPARSE_PAD=1
export HC_CV44_CONV2_OUTLINED=1
```

## 6. 模型转换

完整、已使用的转换命令保存在 `halo_repro/experiments/scripts/HC-FINAL-PHYTIUM-R1.sh`。核心命令为：

```bash
python -m src.halo_core.convert_ncnn \
  --experiment-id HC-FINAL-NC1-R1 \
  --scope "final HC-MAIN-R3 independently validated best checkpoint" \
  --torchscript outputs/halo_core/export/HC-FINAL-E2/halo_packed_raw.torchscript \
  --reference outputs/halo_core/export/HC-FINAL-E2/packed_constant_fp32_ref.bin \
  --export-report outputs/halo_core/export/HC-FINAL-E2/HC-FINAL-E2.json \
  --pnnx /path/to/pnnx \
  --dump-runner build/ncnn_runner/ncnn_dump_output \
  --output-dir results/halo_core_deploy/HC-FINAL-NC1-R1 \
  --report results/halo_core_deploy/HC-FINAL-NC1-R1.json \
  --affinity 0-7 --threads 8 --packing 1 --fill 0.01 \
  --expected-elements 1113600 --max-abs-error 0.001 --timeout-seconds 900
```

预期：输出 `out0` 含 1,113,600 个元素，常量输入数值门槛通过，param/bin 哈希与第 1 节一致。

## 7. 正式推理与测速

统一输入文件 `ncnn_video_input_tensors.bin` 格式为：5 个 little-endian `uint32`（magic=`0x4E54454E`、count、w、h、c），随后是 count 个 planar FP32 CHW 张量。正式文件为 100×`1×3×640×640`，SHA-256：

`6b6702b3aa265e3c4fa7ed99a97a37b54e8b47c04c8599c63bb9bc1bede0746a`

专家整改正式入口：

```bash
bash ../scripts/run_final_model_transfer.sh
bash ../scripts/run_final_default_accuracy.sh
bash ../scripts/run_final_model_matrix.sh
```

检测级测速边界：

- 原始路线：stock NCNN 模型 + decoded-out0 阈值处理 + class-aware NMS；
- HALO 路线：最终 packed-raw 模型 + 精确 HC-D4 异构 DFL/NEON 尾部 + 同参数 NMS；
- 均为 100 输入、5 次独立进程、8 线程、CPU0–7、warmup=5；模型加载、I/O 和 warmup 不计时。

预期正式结果：

| 路线 | mean ms | restart CV |
|---|---:|---:|
| original stock NCNN detection | 40.479020 | 0.649% |
| final model + D4 + stock NCNN | 36.939331 | 0.810% |
| final + cumulative runtime flags00 | 32.931415 | 1.210% |
| final + HC39 | 32.528494 | 0.176% |
| final + HC39 + HC44 | **31.699122** | **0.290%** |

同最终模型自研运行时净收益为 `36.939331→31.699122 ms`，即 `1.165311× / -14.186%`；原始→最终端点为 `1.276976× / -21.690%`，后者必须标注为模型/训练/尾部/运行时复合收益。

首轮 `formal_final_model` 因一条 flags00 运行期干扰导致 CV=10.240%，整体 FAIL 且永久保留；上述数字来自 A7 预注册、未与首轮池化的独立确认轮。

## 8. 准确率复现

```bash
python -m src.halo_core.validate_ncnn_coco \
  --experiment-id HC-REVIEW-R1-FINAL-DEFAULT-ACC \
  --scope "final model default NCNN precision" \
  --param results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.param \
  --bin results/halo_core_deploy/HC-FINAL-NC1-R1/halo_packed_raw.ncnn.bin \
  --data datasets/coco2017/val2017.yaml \
  --annotations datasets/coco2017/annotations/instances_val2017.json \
  --report result.json --predictions predictions.json.gz \
  --reference-report results/halo_core_deploy/HC-FINAL-CV-R1_report.json \
  --imgsz 640 --threads 8 --affinity 0-7 --packing 1 --precision default \
  --conf 0.001 --iou 0.7 --topk 30000 --max-det 300 \
  --map-min 0.375 --max-map-drop 0.003 --multi-label
```

预期 mAP50-95：默认部署精度 `0.3892509604`；同模型 strict FP32 `0.3896072487`；原始 YOLO11n `0.3903152615`。

## 9. 飞腾 PMU 复现

普通用户在 `perf_event_paranoid=3` 下会失败；保留失败日志后，以管理员权限运行，不修改全局 sysctl：

```bash
sudo bash ../scripts/collect_final_model_perf.sh
python3 ../scripts/analyze_final_perf.py --dir results/expert_review/HC-REVIEW-R1/platform_final_model
```

预期 stock→final：cycles/input `431226157→396646137`（-8.019%），IPC `1.2783→1.6345`（+27.864%），cache miss rate `3.8007%→3.4681%`。`perf` 包裹整个进程并包含加载/warmup，只作机制证据，不替代第 7 节内部检测级计时。

## 10. 输入输出样例

模型原始输出为 packed raw FP32/FP16-compatible 张量，随后由 HC-D4 输出检测：

```text
input:  float32 CHW [3,640,640]
raw:    out0, 1,113,600 elements
detect: [x1, y1, x2, y2, score, class_id]
```

真实 COCO 输出样例和预期测速 JSON 见 `../results/samples/`。运行时 A/B 的 fixed100 自描述输出流必须同为：

`77be09ce692f2f0cf61b691c746b65645a9b7b654ca573c369cee6e19f90f99d`

## 11. 结果解释与禁止事项

- PyTorch/ORT/NCNN 只在同一原始图 strict FP32 表中解释为框架差异。
- 原始 NCNN→HALO 最终模型是架构/训练/尾部复合收益。
- 只有 `final_stock→flags00→HC39→HC44` 的相邻同模型差值计入运行时自研贡献。
- packing=0→1 未通过 A4 数值门槛，贡献计 0。
- 自研 `activation_type=7` 融合图不能直接用 stock NCNN；能加载不代表输出正确。
- 所有 SSH 密码、私钥、数据集授权材料和机器凭据均不写入提交包。

## 12. 常见问题

- `perf_event_paranoid=3`：普通用户无法采 PMU；保留失败日志，以管理员权限运行，不修改系统全局 sysctl。
- `illegal instruction`：确认 CPU 支持 ARMv8.2 FP16/DOT，且不要把飞腾专用二进制复制到不兼容机器。
- 输出巨大差异：先核对模型 SHA；检查是否误将含 `activation_type=7` 的融合图交给 stock NCNN。
- 速度波动：确认 governor、CPU affinity、后台负载和温度；污染时废弃完整顺序 block，不能只重跑慢臂。
