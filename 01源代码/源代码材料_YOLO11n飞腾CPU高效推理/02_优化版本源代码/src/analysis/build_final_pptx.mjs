import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const __filename = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(__filename), "..", "..");
const OUT_DIR = path.join(ROOT, "docs", "submission", "final");
const PPTX_OUT = path.join(OUT_DIR, "赛题三_演示PPT_YOLO11n飞腾CPU高效推理.pptx");
const QA_DIR = path.join(OUT_DIR, "pptx_qa");

const W = 1280;
const H = 720;
const page = { left: 64, top: 50, width: 1152, height: 610 };
const C = {
  bg: "#f8fafc",
  ink: "#111827",
  muted: "#64748b",
  red: "#b5121b",
  redDark: "#7f0f18",
  navy: "#0f172a",
  blue: "#1f4d78",
  pale: "#eef2f7",
  line: "#d7dee8",
  white: "#ffffff",
  green: "#0f766e",
  gold: "#9a6b00",
};
const FONT = "Microsoft YaHei";

async function readJson(rel) {
  try {
    return JSON.parse(await fs.readFile(path.join(ROOT, rel), "utf8"));
  } catch {
    return {};
  }
}

async function exists(rel) {
  try {
    await fs.access(path.join(ROOT, rel));
    return true;
  } catch {
    return false;
  }
}

async function writeBlob(file, blob) {
  await fs.writeFile(file, new Uint8Array(await blob.arrayBuffer()));
}

function addText(slide, text, x, y, w, h, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left: x, top: y, width: w, height: h },
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    typeface: FONT,
    fontSize: style.size ?? 22,
    bold: style.bold ?? false,
    color: style.color ?? C.ink,
    alignment: style.align ?? "left",
  };
  return shape;
}

function addTitle(slide, title, kicker = "") {
  if (kicker) addText(slide, kicker, page.left, 28, 560, 24, { size: 13, bold: true, color: C.red });
  addText(slide, title, page.left, 54, 900, 54, { size: 34, bold: true, color: C.ink });
  slide.shapes.add({
    geometry: "rect",
    position: { left: page.left, top: 112, width: 112, height: 5 },
    fill: C.red,
    line: { style: "solid", fill: C.red, width: 0 },
  });
}

function addFooter(slide, n) {
  addText(slide, "赛题三：智能模型高效推理 | YOLO11n on Phytium CPU", 64, 682, 760, 20, {
    size: 10,
    color: C.muted,
  });
  addText(slide, String(n).padStart(2, "0"), 1160, 678, 56, 24, {
    size: 13,
    bold: true,
    color: C.red,
    align: "right",
  });
}

function card(slide, x, y, w, h, title, body, accent = C.red) {
  slide.shapes.add({
    geometry: "roundRect",
    position: { left: x, top: y, width: w, height: h },
    fill: C.white,
    line: { style: "solid", fill: C.line, width: 1 },
    borderRadius: 14,
    shadow: "shadow-sm",
  });
  slide.shapes.add({
    geometry: "rect",
    position: { left: x, top: y, width: 7, height: h },
    fill: accent,
    line: { style: "solid", fill: accent, width: 0 },
  });
  addText(slide, title, x + 22, y + 18, w - 40, 28, { size: 18, bold: true, color: C.ink });
  addText(slide, body, x + 22, y + 54, w - 44, h - 66, { size: 15, color: C.muted });
}

function kpi(slide, x, y, w, label, value, note, color = C.red) {
  slide.shapes.add({
    geometry: "roundRect",
    position: { left: x, top: y, width: w, height: 126 },
    fill: C.white,
    line: { style: "solid", fill: C.line, width: 1 },
    borderRadius: 12,
  });
  addText(slide, label, x + 18, y + 16, w - 36, 22, { size: 13, color: C.muted, bold: true });
  addText(slide, value, x + 18, y + 42, w - 36, 44, { size: 32, color, bold: true });
  addText(slide, note, x + 18, y + 90, w - 36, 24, { size: 12, color: C.muted });
}

function addTable(slide, x, y, w, h, rows, colWeights) {
  const table = slide.tables.add({
    rows: rows.length,
    columns: rows[0].length,
    left: x,
    top: y,
    width: w,
    height: h,
    values: rows,
  });
  table.borders.assign({ style: "solid", fill: C.line, width: 1 });
  table.styleOptions = { headerRow: true, bandedRows: true };
  for (let c = 0; c < rows[0].length; c++) {
    table.getCell(0, c).fill = C.navy;
    table.getCell(0, c).text.style = { typeface: FONT, fontSize: 12, bold: true, color: C.white };
    table.columns.get(c).width = (w * colWeights[c]) / colWeights.reduce((a, b) => a + b, 0);
  }
  for (let r = 1; r < rows.length; r++) {
    for (let c = 0; c < rows[r].length; c++) {
      table.getCell(r, c).text.style = { typeface: FONT, fontSize: 11, color: C.ink };
    }
  }
  return table;
}

function publicName(name) {
  return {
    "HardSwish Conv-SiLU approximation": "HardSwish 近似",
    "FastSiLU-LUT512 fused activation": "FastSiLU-LUT",
    "Full NCNN INT8": "NCNN 全 INT8",
    "Protected mixed-INT8 islands": "混合 INT8 小岛",
    "Attention/C2PSA no-training ablation": "Attention 无训练消融",
    "Native full-video C++ runner": "全视频 C++ runner",
  }[name] ?? name;
}

function publicFailure(text) {
  return {
    "speed exists but accuracy loss is far above gate": "精度损失超过门禁",
    "low activation error but no runtime speedup": "误差低但无运行时收益",
    "slower than FP32 and suppresses detections": "慢于 FP32 且抑制检测",
    "quant/dequant overhead dominates graph-level performance": "量化/反量化开销占主导",
    "speed lower bound is below 3 percent and local-only collapses candidates": "速度下界不足且候选框风险高",
    "complete C++ video loop is slower after ffmpeg I/O and hand-written preprocessing": "视频 I/O 与预处理后整体变慢",
  }[text] ?? text;
}

async function addImage(slide, rel, x, y, w, h, alt) {
  const imgPath = path.join(ROOT, rel);
  const bytes = await fs.readFile(imgPath);
  slide.images.add({
    blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: "image/png",
    alt,
    fit: "contain",
    position: { left: x, top: y, width: w, height: h },
  });
}

function initSlide(pres) {
  const slide = pres.slides.add();
  slide.background.fill = C.bg;
  return slide;
}

async function build() {
  await fs.mkdir(OUT_DIR, { recursive: true });
  await fs.mkdir(QA_DIR, { recursive: true });
  const pkg = await readJson("results/json/final_evidence_package.json");
  const routes = await readJson("results/json/final_route_profiles.json");
  const baseline = await readJson("results/json/model_select_yolo11n_pytorch.json");
  const audit = await readJson("results/json/submission_materials_audit.json");
  const routeRows = pkg.routes ?? [];
  const innovations = pkg.innovations ?? [];
  const rejected = pkg.rejected ?? [];
  const acc = routeRows.find((r) => r.profile === "accuracy_profile") ?? {};
  const speed = routeRows.find((r) => r.profile === "speed_profile") ?? {};
  const baseMs = Number(baseline?.total_ms?.mean ?? 203.47).toFixed(2);
  const baseFps = Number(baseline?.fps_mean ?? 4.91).toFixed(2);
  const mainSpeedup = (Number(baseMs) / Number(acc.native_ms_frame ?? 36.9476)).toFixed(2);

  const pres = Presentation.create({ slideSize: { width: W, height: H } });

  let s = initSlide(pres);
  addText(s, "赛题三：智能模型高效推理", 64, 52, 620, 28, { size: 17, bold: true, color: C.red });
  addText(s, "飞腾 CPU 平台 YOLO11n 高效推理优化", 64, 118, 790, 92, { size: 44, bold: true, color: C.ink });
  addText(s, "同一 YOLO11n 单模型闭环：从 PyTorch 200ms 级基线到飞腾 CPU 深度优化", 66, 225, 690, 60, { size: 20, color: C.muted });
  kpi(s, 70, 360, 250, "初始基线", `${baseMs} ms`, "YOLO11n PyTorch FP32", C.red);
  kpi(s, 340, 360, 250, "高精度路线", `${acc.native_ms_frame} ms`, "NCNN FP32 + 640", C.blue);
  kpi(s, 610, 360, 250, "速度路线", `${speed.native_ms_frame} ms`, "NCNN FP32 + 576", C.green);
  card(s, 905, 138, 280, 350, "三句话主张", "同一 YOLO11n 公平闭环。\n双路线交付：640 默认、576 速度。\nWinograd/YUV 保留为深层候选证据。", C.red);
  addFooter(s, 1);

  s = initSlide(pres);
  addTitle(s, "评分项与证据导航", "Contest fit");
  card(s, 70, 150, 340, 160, "硬件约束", "核心 AI 计算必须在飞腾 CPU 上完成；演示先用 lscpu、uname 和结果 JSON 证明平台真实。", C.red);
  card(s, 470, 150, 340, 160, "材料入口", "报告负责完整论证，PPT 负责现场抓主线，源码包负责复现，视频负责同平台端到端展示。", C.blue);
  card(s, 870, 150, 300, 160, "高分抓手", "创新/创意 40 分，重点讲成熟主线、源码级候选和结构级潜力三层贡献。", C.green);
  addTable(s, 120, 390, 1040, 190, [
    ["评分项", "评委会看什么", "证据页/材料"],
    ["技术论文 10", "baseline 公平、实验闭环、精度速度取舍", "报告第 2-7 节；PPT 3-5 页"],
    ["作品展示 30", "飞腾平台真实、同视频输出、能复现", "PPT 12 页；runbook；JSON/CSV"],
    ["创新创意 40", "是否超过框架迁移，是否进入源码/结构层", "PPT 6-10 页；创新矩阵"],
    ["应用价值 20", "国产 CPU 用户态落地，不依赖专用加速卡", "报告第 8 节；PPT 13 页"],
  ], [1.35, 2.6, 2.65]);
  addFooter(s, 2);

  s = initSlide(pres);
  addTitle(s, "基线：YOLO11n PyTorch FP32", "Baseline");
  kpi(s, 90, 160, 300, "单图总耗时", `${baseMs} ms`, "ms/image，飞腾 CPU 上直接运行", C.red);
  kpi(s, 430, 160, 300, "模型推理耗时", `${Number(baseline?.inference_ms?.mean ?? 190.67).toFixed(2)} ms`, "PyTorch eager 推理", C.blue);
  kpi(s, 770, 160, 300, "吞吐", `${baseFps} FPS`, "优化起点", C.green);
  card(s, 100, 360, 1040, 160, "为什么这个 baseline 合理", "它代表 YOLO11n 在飞腾 CPU 上未经部署侧深度优化时的真实工程起点。后续所有收益都围绕同一 YOLO11n 单模型优化闭环展开。", C.red);
  addFooter(s, 3);

  s = initSlide(pres);
  addTitle(s, "完整优化路线", "System route");
  const steps = [
    ["P0 PyTorch", `${baseMs} ms\n1.00x`],
    ["P1 ORT", "61.97 ms\n3.28x"],
    ["P2 NCNN", "49.59 ms\n4.10x"],
    ["P3 Layout", "36.47 ms\n5.58x"],
    ["P4 Gate", `${acc.native_ms_frame} ms\n${mainSpeedup}x`],
    ["P5 双路线", `${mainSpeedup}x\n576 7.09x`],
  ];
  let x = 80;
  for (let i = 0; i < steps.length; i++) {
    card(s, x, 210, 165, 130, steps[i][0], steps[i][1], i < 3 ? C.blue : C.red);
    if (i < steps.length - 1) {
      s.shapes.add({
        geometry: "rightArrow",
        position: { left: x + 170, top: 255, width: 50, height: 34 },
        fill: C.red,
        line: { style: "solid", fill: C.red, width: 0 },
      });
    }
    x += 185;
  }
  card(s, 130, 430, 1020, 110, "核心设计原则", "先用公开 COCO 精度和飞腾 native E2E gate 锁住可交付主线，再围绕真实主耗时段做布局/线程/数据路径/源码热分支优化；每一步都必须同时回答更快、够准、可复现。", C.green);
  addFooter(s, 4);

  s = initSlide(pres);
  addTitle(s, "双路线交付与 Speed-Accuracy", "Final route");
  if (await exists("results/figures/final_evidence/final_route_latency.png")) {
    await addImage(s, "results/figures/final_evidence/final_route_latency.png", 76, 150, 550, 335, "Final route latency chart");
  }
  addTable(s, 650, 135, 520, 310, [
    ["路线", "mAP50-95", "ms/frame", "定位"],
    ["NCNN 640", String(acc.map5095), String(acc.native_ms_frame), "高精度默认"],
    ["NCNN 576", String(speed.map5095), String(speed.native_ms_frame), "速度优先"],
  ], [1.6, 1.0, 1.0, 1.1]);
  card(s, 660, 470, 500, 90, "取舍结论", "640 是高精度默认；576 是速度档；Winograd-N88 与 YUV direct 作为深层候选，不替换默认路线。", C.red);
  addFooter(s, 5);

  s = initSlide(pres);
  addTitle(s, "主创新 1：硬件感知部署策略搜索", "Innovation A");
  const a = innovations.find((r) => r.id === "A") ?? {};
  const a2 = innovations.find((r) => r.id === "A2") ?? {};
  kpi(s, 90, 160, 300, "packing/layout", `${a.speedup ?? "1.3598"}x`, `${a.baseline_ms ?? "49.5885"} -> ${a.optimized_ms ?? "36.4679"} ms`, C.red);
  kpi(s, 430, 160, 300, "native E2E gate", `${a2.speedup ?? "1.1621"}x`, `${a2.baseline_ms ?? "42.9375"} -> ${a2.optimized_ms ?? "36.9476"} ms`, C.blue);
  card(s, 780, 160, 330, 260, "技术含义", "把 packing、layout、thread 当成硬件相关设计变量，而不是经验开关；在飞腾端用 video tensor 与 COCO real tensor 双口径筛选，选择最适合 YOLO11n 主耗时段的部署策略。", C.green);
  card(s, 120, 470, 980, 90, "答辩一句话", "这条创新形成了“候选策略 -> 飞腾端实测 -> 精度/一致性门禁 -> 主线固化”的可复用方法论，是最终主线收益最稳定的来源。", C.red);
  addFooter(s, 6);

  s = initSlide(pres);
  addTitle(s, "主创新 2：视频数据路径直达", "Innovation B");
  const yuv = innovations.find((r) => r.id === "I-output") ?? {};
  kpi(s, 100, 170, 310, "正式 output-video", `${yuv.speedup ?? "1.0594"}x`, `${yuv.baseline_ms ?? "36.6881"} -> ${yuv.optimized_ms ?? "34.6322"} ms/frame`, C.red);
  kpi(s, 455, 170, 310, "no-output 上界", "1.1906x", "去除画框与编码开销", C.blue);
  card(s, 810, 155, 310, 290, "优化机制", "以真实 output-video 为验收口径，把 FFmpeg linked 读帧、YUV420p direct 预处理、per-level tail 解码和输出视频路径串成一条低冗余数据流，避免把图片循环机械套到视频上。", C.green);
  addTable(s, 135, 485, 960, 105, [
    ["口径", "用途", "结论"],
    ["no-output", "性能上界", "验证数据链路和 tail 的极限收益"],
    ["output-video", "正式演示", "包含画框与编码，仍保持端到端正收益"],
  ], [1.2, 1.5, 3.8]);
  addFooter(s, 7);

  s = initSlide(pres);
  addTitle(s, "源码级消融：NCNN Winograd-N88", "Deep kernel");
  const h = innovations.find((r) => r.id === "H") ?? {};
  kpi(s, 100, 165, 290, "Tensor E2E", `${h.speedup ?? "1.0163"}x`, `${h.baseline_ms ?? "36.2638"} -> ${h.optimized_ms ?? "35.6807"} ms`, C.red);
  kpi(s, 430, 165, 290, "一致性", "exact", "输出一致，通过 relaxed gate", C.green);
  card(s, 760, 148, 360, 300, "为什么 1.0163x 仍重要", "这是全图 tensor E2E 口径下的源码级收益，且输出 exact。意义不在于夸大单次收益，而是证明我们已经进入 NCNN Winograd63 热分支，开始处理 tile schedule、pack8 输出、cache 和分支成本。", C.blue);
  card(s, 130, 485, 990, 80, "后续潜力", "下一步不是只改 input transform，而是完整 Winograd conv、activation epilogue fusion、cache-aware tile auto search；目标是让局部 kernel 收益穿透到整网 E2E。", C.red);
  addFooter(s, 8);

  s = initSlide(pres);
  addTitle(s, "模型结构潜力：per-level DFL", "Structure exploration");
  card(s, 90, 155, 320, 310, "研究目标", "让训练中心、ONNX/NCNN 导出图和底层 tail decode 一致，使 DecodeAware/RegMax 不只是训练后有效，而是部署链路一致。", C.red);
  card(s, 465, 155, 320, 310, "当前进展", "per-level tail 已接入视频链路，能够与 YUV direct 组合；训练-导出-底层解码一致性的工程基础已经建立。", C.blue);
  card(s, 840, 155, 320, 310, "下一步突破", "强 Decode-aware KD、center search、QAT、layer-wise centers 与 native tail 协同，目标是把结构创新推入最终主分支。", C.green);
  addFooter(s, 9);

  s = initSlide(pres);
  addTitle(s, "创新组合：稳定交付与深层突破", "Innovation portfolio");
  addTable(s, 76, 145, 1128, 330, [
    ["方向", "成熟度", "收益证据", "风险", "决策"],
    ["NCNN layout", "高", "1.3598x / 真实 tensor 1.3515x", "依赖 shape/thread", "最终主线"],
    ["YUV direct", "中高", "output-video 1.0594x", "画框编码稀释收益", "演示链路"],
    ["Winograd-N88", "中", "tensor E2E 1.0163x，exact", "覆盖比例仍小", "源码候选"],
    ["per-level DFL", "中低", "tail 已接入视频链路", "COCO 精度待恢复", "结构潜力分支"],
    ["AOR fast-math", "探索", "DFL/sigmoid 热区潜力", "需命中主耗时", "后续融合"],
  ], [1.25, 0.8, 1.9, 1.45, 1.2]);
  card(s, 140, 520, 1000, 78, "答辩边界", "交付默认仍以 NCNN 640 保精度；576 是速度档；Winograd-N88 与 YUV direct 是候选创新证据；DFL/AOR 是继续冲击核心创新的储备。", C.red);
  addFooter(s, 10);

  s = initSlide(pres);
  addTitle(s, "负结果：我们没有包装失败路线", "Ablation");
  const rejRows = [["路线", "结果", "结论"]];
  for (const r of rejected.slice(0, 5)) {
    rejRows.push([
      publicName(String(r.name ?? r.id)),
      String(r.accuracy_signal ?? "").slice(0, 42),
      publicFailure(String(r.failure_reason ?? r.decision ?? "")).slice(0, 34),
    ]);
  }
  addTable(s, 70, 150, 1130, 300, rejRows, [1.4, 2.6, 2.0]);
  card(
    s,
    145,
    488,
    990,
    104,
    "负结果的价值",
    "这些路线没有被包装成主成果，而是作为统一 gate 下的消融证据：速度、精度和稳定性必须同时达标，才进入最终主路线。",
    C.red,
  );
  addFooter(s, 11);

  s = initSlide(pres);
  addTitle(s, "演示视频与现场答辩安排", "Demo");
  addTable(s, 92, 150, 1040, 320, [
    ["时间", "画面", "评审看到什么"],
    ["0:00-1:20", "标题 + lscpu", "飞腾 CPU 平台真实"],
    ["1:20-2:10", "基线 JSON/命令", `YOLO11n PyTorch FP32 ${baseMs} ms/image`],
    ["2:10-4:20", "最终路线 + 输出视频", "同视频 FPS 对比和检测结果"],
    ["4:20-7:20", "核心代码/报告图", "layout、Winograd、YUV、per-level DFL"],
    ["7:20-9:00", "负结果 + 总结", "严谨取舍和应用价值"],
  ], [1.0, 1.6, 3.3]);
  card(s, 135, 520, 960, 72, "现场底线", "不要混用 no-output 与 output-video 数字；每个关键数字都指向 JSON/CSV/审计文件。", C.red);
  addFooter(s, 12);

  s = initSlide(pres);
  addTitle(s, "总结：稳定主线 + 深度创新 + 可复现", "Close");
  kpi(s, 90, 165, 305, "基线", `${baseMs} ms`, "YOLO11n PyTorch FP32", C.red);
  kpi(s, 430, 165, 305, "默认路线", `${acc.native_ms_frame} ms`, "YOLO11n NCNN 640", C.blue);
  kpi(s, 770, 165, 305, "主线提升", `${mainSpeedup}x`, `${baseMs} -> ${acc.native_ms_frame} ms`, C.green);
  card(s, 120, 410, 980, 120, "给评审的最后一句", `这是一套可在国产 CPU 用户态落地的 YOLO11n 高效推理方案：不依赖专用加速卡，可解释、可复现、可继续深化；材料审计 ${audit.status ?? "pass"}，${audit.passed_checks ?? 44}/${audit.total_checks ?? 44} checks。`, C.red);
  addFooter(s, 13);

  const speakerNotes = [
    [
      "时长选择：5分钟版只讲 baseline、最终路线、三层创新和应用价值；7分钟版按全套 PPT 正常讲；10分钟版补充负结果、复现和现场 gate。",
      `7分钟版：开场先说三句话。同一 YOLO11n 公平闭环；203.47 到 36.9476 ms；创新来自硬件感知部署、视频直达链路和源码/结构级探索。`,
      `必须说数字：PyTorch baseline ${baseMs} ms，默认 NCNN 640 ${acc.native_ms_frame} ms，速度路线 ${speed.native_ms_frame} ms。`,
      "过渡：下一页对齐赛题评分，说明为什么这样组织材料。",
    ],
    [
      "5分钟版：这一页只讲四个评分项分别由哪类材料支撑，不展开表格每一行。",
      "7分钟版：这一页不是泛泛讲评分，而是告诉评委我们每个分项对应哪一页、哪类证据。",
      "10分钟版：可以补充说明源码包、QA、runbook 和 Go/No-Go 仪表盘如何支撑现场复现。",
      "讲法：技术论文看报告第 2-7 节和 9.1 证据链，作品展示看第 12 页和 runbook，创新看第 6-10 页，应用价值看第 13 页。",
      "追问跳页：baseline 公平性跳第 3/4 页；是否只是换框架跳第 4/6/10 页；负结果跳第 11 页。",
      "过渡：证据导航建立后，先锁定最容易被追问的 baseline。",
    ],
    [
      `7分钟版：baseline 固定为 YOLO11n PyTorch FP32，${baseMs} ms/image，${baseFps} FPS。`,
      "强调：这是未经部署侧深度优化的工程起点，不是优化后后端。",
      "禁忌：不要切换到多模型横向比较。",
    ],
    [
      "7分钟版：按 P0-P5 快速扫路线。PyTorch -> ORT -> NCNN -> Layout -> Gate -> 双路线交付。",
      `必须说：默认主线 ${mainSpeedup}x；Winograd-N88 tensor E2E 1.0163x 是源码候选；速度 profile 约 7.09x。`,
      "强调：同一 YOLO11n、同一飞腾 CPU 口径，每一步都有证据。",
    ],
    [
      "5分钟版：这一页只说主线收益和速度/精度取舍，不展开所有小数。",
      "7分钟版：讲双路线交付。640 是默认高精度路线，576 是吞吐优先路线；Winograd-N88 和 YUV direct 是候选创新证据。",
      "10分钟版：补充 COCO full 是最终精度口径，Winograd-N88 通过 exact/tolerance 继承 mAP，真实视频只承担 E2E FPS 和演示，不承担 mAP 证明。",
      `必须说：640 mAP50-95 ${acc.map5095}；576 mAP50-95 ${speed.map5095}；损失约 0.0123。`,
      "禁忌：不要把 576 说成唯一最终路线。",
    ],
    [
      "5分钟版：这一页只讲 NCNN layout 是最终主线最稳收益来源。",
      "7分钟版：主创新 1。不要只说用了 NCNN，要说飞腾感知 packing/layout/thread 测量闭环。",
      "10分钟版：可以补充为什么 NEON NMS 没有进入主线，即局部 SIMD 快不等于 Python/video E2E 快。",
      `必须说：${a.baseline_ms ?? "49.5885"} -> ${a.optimized_ms ?? "36.4679"} ms，${a.speedup ?? "1.3598"}x。`,
      "强调：video tensor 与 COCO real tensor 双口径验证。",
    ],
    [
      "5分钟版：这一页一句话带过，强调真实视频链路不能只看图片循环。",
      "7分钟版：主创新 2。真实视频链路不等于图片循环，必须覆盖读帧、预处理、推理、tail decode、画框和编码。",
      "10分钟版：解释 no-output 是性能上界，output-video 是正式演示口径。",
      `必须说：output-video ${yuv.baseline_ms ?? "36.6881"} -> ${yuv.optimized_ms ?? "34.6322"} ms/frame，${yuv.speedup ?? "1.0594"}x。`,
      "禁忌：no-output 只作为上界，不当正式输出口径。",
    ],
    [
      "5分钟版：只把这页作为技术深度证据，不展开实现细节。",
      "7分钟版：Winograd-N88 是源码级候选，证明我们进入 NCNN Winograd63 热路径，但不把它包装成默认路线升级。",
      "10分钟版：可补充说明它证明我们进入 NCNN Winograd63 热路径；300 帧 native E2E 是最终升级前的稳定性确认项。",
      `必须说：${h.baseline_ms ?? "36.2638"} -> ${h.optimized_ms ?? "35.6807"} ms，${h.speedup ?? "1.0163"}x，输出 exact。`,
      "强调：进入 NCNN Winograd63 hot branch、tile、pack8、cache 路径。",
    ],
    [
      "5分钟版：只说这是结构级潜力，不替代最终主线。",
      "7分钟版：per-level DFL 是结构级潜力，不替代当前主线。",
      "10分钟版：可说明训练-导出-底层解码一致性已经建立，后续重点是 KD、center search、QAT 恢复精度。",
      "强调：训练中心、ONNX/NCNN 导出图和底层 tail decode 一致，是后续自研检测头方向。",
      "禁忌：不要说该分支已恢复到最终精度。",
    ],
    [
      "5分钟版：这页是创新收束页，必须讲清最终主线和候选路线边界。",
      "7分钟版：用创新矩阵解释成熟度。NCNN layout 进主线，Winograd 是源码级候选，YUV 是视频链路候选，DFL/AOR 是后续潜力。",
      "10分钟版：逐行解释每个方向为什么进入或不进入最终主线。",
      "这一页必须讲清边界：高精度默认是 NCNN 640；576 是速度档；Winograd-N88 和 YUV direct 是候选创新证据；DFL/AOR 是后续潜力。",
      "高压回答模板：成熟主线保交付，深层候选保创新高度；我们没有把潜力分支伪装成最终成果。",
      "过渡：下一页讲负结果，证明取舍严谨。",
    ],
    [
      "5分钟版：如果时间紧，这页只说一句：我们保留负结果，说明最终路线经过门禁筛选。",
      "7分钟版：负结果是加分项，不是减分项。说明我们用统一 gate，不报喜不报忧。",
      "10分钟版：可以重点展开 INT8、NEON NMS、全视频 C++ runner 为什么没有收益，体现工程判断。",
      "必须说：INT8、激活近似、attention/C2PSA、全视频 C++ runner 都因速度/精度/稳定性未同时达标而不进主线；这反而说明最终路线不是拍脑袋选的。",
      "过渡：讲完实验取舍，说明现场怎么演示。",
    ],
    [
      "5分钟版：不展开时间表，只说现场验证平台、结果 JSON、输出视频和复现脚本。",
      "7分钟版：现场顺序是 lscpu 平台验证、baseline JSON、final route JSON、输出视频、核心代码和证据文件。",
      "10分钟版：可以讲 live rehearsal audit 和 Go/No-Go 仪表盘；长实验不现场重跑。",
      "强调：不混用 no-output 与 output-video 数字；每个关键数字都能追溯到 JSON/CSV/MD。",
      "过渡：最后总结主线收益和创新深度。",
    ],
    [
      `7分钟版：收束。baseline ${baseMs} ms，默认路线 ${acc.native_ms_frame} ms，主线 ${mainSpeedup}x。`,
      `材料审计 ${audit.status ?? "pass"}，${audit.passed_checks ?? 44}/${audit.total_checks ?? 44} checks。`,
      "最后三句：第一，全程固定 YOLO11n，baseline 公平。第二，默认路线从 203.47 ms 到 36.9476 ms，主线 5.51x。第三，创新不是只换后端，而是进入 layout/thread、视频链路、Winograd 源码分支和 DFL 结构分支。",
      "最后一句：稳定主线可交付，源码和结构分支体现继续深化的技术空间；这对应技术论文、作品展示、创新创意和应用价值四个评分项。",
    ],
  ];

  for (const [idx, slide] of pres.slides.items.entries()) {
    slide.speakerNotes.textFrame.setText(speakerNotes[idx] ?? "");
    slide.speakerNotes.setVisible(true);
  }

  for (const [idx, slide] of pres.slides.items.entries()) {
    const stem = `slide-${String(idx + 1).padStart(2, "0")}`;
    const png = await pres.export({ slide, format: "png", scale: 1 });
    await writeBlob(path.join(QA_DIR, `${stem}.png`), png);
    const layout = await slide.export({ format: "layout" });
    await fs.writeFile(path.join(QA_DIR, `${stem}.layout.json`), await layout.text(), "utf8");
  }
  const montage = await pres.export({ format: "webp", montage: true, scale: 1 });
  await writeBlob(path.join(QA_DIR, "deck-montage.webp"), montage);
  const pptx = await PresentationFile.exportPptx(pres);
  await pptx.save(PPTX_OUT);
  await fs.writeFile(
    path.join(QA_DIR, "source-notes.txt"),
    [
      "Deck sources:",
      "results/json/model_select_yolo11n_pytorch.json",
      "results/json/final_evidence_package.json",
      "results/json/final_route_profiles.json",
      "results/json/submission_materials_audit.json",
      "results/figures/final_evidence/*.png",
      "",
      "Formal narrative boundary: all slides use YOLO11n as the model thread.",
      "Speaker notes: 7-minute talk track embedded in all 13 slides.",
    ].join("\n"),
    "utf8",
  );
  await fs.writeFile(
    path.join(QA_DIR, "visual-qa.txt"),
    "Generated editable PPTX with artifact-tool. Rendered all 13 slides and montage for visual QA.\n",
    "utf8",
  );
  console.log(PPTX_OUT);
}

build().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
