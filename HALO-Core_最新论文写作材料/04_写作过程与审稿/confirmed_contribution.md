# Confirmed Contribution

## Core Contribution

| Field | Content |
|---|---|
| Main contribution statement | 提出并实现面向飞腾 D3000 的 YOLO11n 高效推理优化系统 HALO-Core：通过框架优化与自研卷积/运行时优化的分层协同获得最终部署性能，并以四路线统一比较和单变量消融分别证明总体优势与自研独立贡献。 |
| Contribution type | new system；以自研方法和分析/基准证据为核心的系统贡献。 |
| One-sentence reviewer payoff | 论文不仅展示 YOLO11n 在飞腾 D3000 上从 PyTorch 到 HC-CV44 的完整提升，还能明确证明其中哪些收益来自框架、哪些来自项目自研卷积与数据流优化。 |

## Why This Contribution Is Needed

| Field | Content |
|---|---|
| Field problem | 在无专用加速卡的国产 AArch64 CPU 上部署实时目标检测，需要同时满足低延迟、精度受控、真实视频可用和结果可复现。 |
| Specific gap | 现有模型与推理框架提供通用部署和 ARM 优化能力，但没有自动解决 YOLO11n 固定部署图在飞腾 D3000 上的具体热点，也不能自动区分框架迁移、参数配置、图/量化和项目新增内核各自贡献。 |
| Concrete challenge | 不同路线存在框架、模型图、输出协议和计时边界差异；局部内核优化还可能被 padding、分配、缓存、线程和视频链开销抵消，因此必须同时解决目标 shape 的实现问题和公平归因问题。 |
| Why prior work leaves it unresolved | YOLOv10、RT-DETR、MobileNetV4 等主要改进模型结构；TensorIR、Ansor、ROLLER 和 Welder提供通用编译/调度方法；NCNN、ORT、ACL、XNNPACK 提供通用运行时能力；ARM 直接卷积与 Winograd 研究覆盖其他平台或卷积集合。它们未给出当前 YOLO11n—D3000—HC-CV44 组合上的三项具体内核实现、四路线统一比较和真实视频/COCO/一致性联合证据。 |

## How This Paper Responds

| Field | Content |
|---|---|
| Design response | 以 PyTorch、ORT、初赛最终 NCNN 和 HC-CV44 构成系统演进路线；在最终执行层新增 Conv1 no-pad/Ho16、Conv7 最小边界 padding+outlined 热路径、Conv2 shape-first+outlined-H10，并结合混合精度图与输出协议、线程/运行时配置形成 HALO-Core。 |
| Evidence required | 同输入同协议的四路线性能与精度；每项自研内核的固定父版本单开关 A/B；输出一致性；真实视频晋级；完整链与前向分界；全量 COCO 精度；飞腾平台与机制证据；失败实验和复现命令。 |
| Evidence available | 统一视频四路线前向为 PyTorch `182.135`、ORT `65.154`、初赛 NCNN `40.614`、HC-CV44 `26.660 ms`；最终部署视频推理段 `26.673231 ms`、完整链 `48.864424 ms`；冻结张量四路线与等语义核心报告；Conv1、Conv7、Conv2 分别节省 `1.08075`、`0.5557`、`0.8563 ms`，均 6/6 获胜；Conv2 相邻视频节省 `0.705737 ms`；96 注册输出逐字节一致；COCO val2017 5000 图 `mAP50-95=0.377431361`，相对 FP32 parent 为 `-0.002407244`；实验台账和复现包可追溯。 |
| Evidence missing | 当前 HC-CV44 身份闭环的 PMU 数据仍弱于速度/一致性证据，既有 PMU 只能作历史机制旁证；没有 ACL/XNNPACK/TVM 同机强基线、第二 ARM CPU 或第二输入尺寸；Conv1/Conv7 没有与 Conv2 同等强度的相邻完整视频单项门。因此主张限定于本机、本图和现有四路线，不声称通用 ARM SOTA。 |

## Claim Boundary

| Field | Content |
|---|---|
| Strong claims allowed | 在冻结的 D3000、YOLO11n、640×640、线程和计时协议下，HC-CV44 在四条正式路线中取得最低延迟；最终 COCO 精度损失处于预设预算内；三项自研卷积在各自固定父版本上均产生稳定、输出一致的条件收益；Conv2 的收益同时通过冻结张量与完整视频晋级。 |
| Claims to soften or avoid | 不把 PyTorch→HC-CV44、ORT→HC-CV44 或初赛 NCNN→HC-CV44 的全部差值称为自研卷积收益；不把三个消融相加；不声称零精度损失、NMS-free、完整视频链为 `26.673231 ms`、ARM CPU SOTA、通用于所有 CPU/输入或优于未实测的 ACL/XNNPACK/TVM。 |
| Novelty risk | 审稿人可能指出 shape specialization、no-pad、Winograd、outlining、量化和框架协同均有先例。本文的回答是：不把这些一般概念声明为首次，而把创新限定为针对 D3000 上当前 YOLO11n 热点的具体内核/数据流实现，以及将其与四路线、单开关消融、真实视频、精度和失败台账组成可复核系统。 |
| Significance risk | 审稿人可能认为三项优化过于局部或只在单平台有效。本文以四路线总体效果证明工程价值，以等语义核心和真实视频证明局部工作进入部署系统，并通过完整复现和明确适用边界使结果成为可迁移的方法案例，而不是夸大的通用结论。 |

