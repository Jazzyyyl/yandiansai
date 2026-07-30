-- Source table contract:
--   evidence_snapshot(record_type, route, scene, rep, item, ms, total_ms,
--                     frames, share_pct, notes)
-- The table is loaded from HC-INFERENCE-BOTTLENECK-EVIDENCE.csv with numeric
-- typing for rep, ms, total_ms, frames, and share_pct.

-- query: current_stages
SELECT
  CASE item
    WHEN 'inference_ms' THEN '网络前向'
    WHEN 'read_ms' THEN '视频读取'
    WHEN 'encode_ms' THEN '视频编码'
    WHEN 'decode_ms' THEN '输出解码'
    WHEN 'preprocess_ms' THEN '预处理'
    WHEN 'draw_ms' THEN '绘制'
    WHEN 'nms_ms' THEN 'NMS'
  END AS stage,
  ms AS latency_ms,
  share_pct,
  total_ms,
  frames
FROM evidence_snapshot
WHERE record_type = 'formal_overall' AND route = 'halo640_rt7'
ORDER BY latency_ms DESC;

-- query: headline_formal
WITH current AS (
  SELECT MAX(total_ms) AS total_ms,
         MAX(CASE WHEN item = 'inference_ms' THEN ms END) AS inference_ms,
         MAX(CASE WHEN item = 'inference_ms' THEN share_pct END) AS inference_share_pct
  FROM evidence_snapshot
  WHERE record_type = 'formal_overall' AND route = 'halo640_rt7'
), baseline AS (
  SELECT MAX(total_ms) AS total_ms
  FROM evidence_snapshot
  WHERE record_type = 'formal_overall' AND route = 'prelim_yolo640'
)
SELECT current.total_ms,
       baseline.total_ms AS baseline_total_ms,
       current.inference_ms,
       current.inference_share_pct / 100.0 AS inference_share,
       (baseline.total_ms - current.total_ms) / baseline.total_ms AS latency_reduction,
       baseline.total_ms / current.total_ms AS speedup
FROM current CROSS JOIN baseline;

-- query: stage_savings
WITH baseline AS (
  SELECT item, ms, total_ms
  FROM evidence_snapshot
  WHERE record_type = 'formal_overall' AND route = 'prelim_yolo640'
), halo AS (
  SELECT item, ms, total_ms
  FROM evidence_snapshot
  WHERE record_type = 'formal_overall' AND route = 'halo640_rt7'
)
SELECT
  CASE baseline.item
    WHEN 'inference_ms' THEN '网络前向'
    WHEN 'encode_ms' THEN '视频编码'
    WHEN 'read_ms' THEN '视频读取'
    WHEN 'preprocess_ms' THEN '预处理'
    WHEN 'nms_ms' THEN 'NMS'
    WHEN 'draw_ms' THEN '绘制'
    WHEN 'decode_ms' THEN '输出解码'
  END AS stage,
  baseline.ms AS baseline_ms,
  halo.ms AS halo_ms,
  baseline.ms - halo.ms AS saved_ms,
  100.0 * (baseline.ms - halo.ms) /
    (baseline.total_ms - halo.total_ms) AS contribution_pct
FROM baseline JOIN halo USING (item)
ORDER BY saved_ms DESC;

-- query: operator_profile
SELECT
  CASE item
    WHEN 'convolution' THEN '卷积'
    WHEN 'swish' THEN 'SiLU / Swish'
    WHEN 'unprofiled_residual' THEN '未插桩残差'
    WHEN 'concat' THEN 'Concat'
    WHEN 'slice' THEN 'Slice'
    WHEN 'depthwise_conv' THEN '深度卷积'
    WHEN 'split' THEN 'Split'
    WHEN 'convert_packing' THEN 'Packing 转换'
  END AS operator,
  AVG(ms) AS latency_ms,
  100.0 * AVG(ms) / AVG(total_ms) AS share_pct,
  COUNT(*) AS restarts
FROM evidence_snapshot
WHERE record_type = 'source_operator'
GROUP BY item
ORDER BY latency_ms DESC;

-- query: headline_operator
WITH per_item AS (
  SELECT item, AVG(ms) AS latency_ms, AVG(total_ms) AS total_ms
  FROM evidence_snapshot
  WHERE record_type = 'source_operator'
  GROUP BY item
)
SELECT
  MAX(CASE WHEN item = 'convolution' THEN latency_ms END) AS convolution_ms,
  MAX(CASE WHEN item = 'convolution' THEN latency_ms / total_ms END) AS convolution_share,
  MAX(total_ms) AS profiled_network_ms
FROM per_item;

-- query: conv_resolution
SELECT REPLACE(item, 'x', '×') AS resolution,
       ms AS latency_ms,
       share_pct,
       total_ms AS convolution_total_ms
FROM evidence_snapshot
WHERE record_type = 'conv_resolution'
ORDER BY latency_ms DESC;

-- query: conv_branch
SELECT
  CASE item
    WHEN 'sgemm' THEN 'SGEMM（含 1×1）'
    WHEN 'winograd63' THEN 'Winograd F(6×6,3×3)'
    WHEN 'direct_3x3s2_pack8' THEN 'Direct 3×3 s2 pack8'
    WHEN 'direct_3x3s2_pack1to8' THEN 'Direct 3×3 s2 pack1→8'
    WHEN 'winograd43' THEN 'Winograd F(4×4,3×3)'
    WHEN 'other_conv_overhead' THEN '卷积其余开销'
  END AS branch,
  AVG(ms) AS latency_ms,
  100.0 * AVG(ms) / AVG(total_ms) AS share_of_convolution_pct,
  COUNT(*) AS restarts
FROM evidence_snapshot
WHERE record_type = 'conv_branch'
GROUP BY item
ORDER BY latency_ms DESC;

-- query: rt7_profile
SELECT
  CASE item
    WHEN '160x160_32_32' THEN '160×160，32→32（1 层）'
    WHEN '80x80_80_80_x2' THEN '80×80，80→80（2 层）'
    WHEN '80x80_96_128' THEN '80×80，96→128（1 层）'
  END AS shape_group,
  CASE item WHEN '80x80_80_80_x2' THEN 2 ELSE 1 END AS layers,
  AVG(ms) AS latency_ms,
  100.0 * AVG(ms) / AVG(total_ms) AS share_pct,
  COUNT(*) AS restarts
FROM evidence_snapshot
WHERE record_type = 'rt7_hit'
GROUP BY item
ORDER BY latency_ms DESC;

-- query: headline_rt7
WITH per_restart AS (
  SELECT rep, SUM(ms) AS selected_ms, MAX(total_ms) AS total_ms
  FROM evidence_snapshot
  WHERE record_type = 'rt7_hit'
  GROUP BY rep
), formal_delta AS (
  SELECT
    MAX(CASE WHEN route = 'halo640_base' AND item = 'inference_ms' THEN ms END) -
    MAX(CASE WHEN route = 'halo640_rt7' AND item = 'inference_ms' THEN ms END) AS inference_saved_ms
  FROM evidence_snapshot
  WHERE record_type = 'formal_overall'
)
SELECT AVG(selected_ms) AS selected_microkernel_ms,
       AVG(selected_ms) / AVG(total_ms) AS selected_microkernel_share,
       formal_delta.inference_saved_ms
FROM per_restart CROSS JOIN formal_delta;

-- query: scene_summary
SELECT scene,
       MAX(total_ms) AS total_ms,
       MAX(frames) AS frames,
       MAX(CASE WHEN item = 'inference' THEN ms END) AS inference_ms,
       MAX(CASE WHEN item = 'inference' THEN share_pct END) AS inference_share_pct,
       MAX(CASE WHEN item = 'io_read_encode' THEN ms END) AS io_ms,
       MAX(CASE WHEN item = 'io_read_encode' THEN share_pct END) AS io_share_pct,
       MAX(CASE WHEN item = 'other' THEN ms END) AS other_ms,
       MAX(CASE WHEN item = 'other' THEN share_pct END) AS other_share_pct
FROM evidence_snapshot
WHERE record_type = 'scene_component'
GROUP BY scene
ORDER BY total_ms DESC;
