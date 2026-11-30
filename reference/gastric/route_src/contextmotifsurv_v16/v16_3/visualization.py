"""Bounded publication of existing V16-3 results with PIL/SVG and local HTML.

Patch-grid images are illustrations only. All displayed numeric measurements
come from registered exact-support result tables; no scientific computation,
new WSI pixels, model fitting or external assets are used here.
"""
from __future__ import annotations

import base64
import colorsys
import html
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import common as c

OUT = c.RESULT / "visualization"
OFFSETS = ("dx056_dy000", "dx000_dy056", "dx056_dy056")
BLUE, TEAL, RED, GOLD = "#3366a5", "#188579", "#a74640", "#a87a21"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _latest(root: Path):
    for path in sorted(root.glob("attempt*/attempt.json"), reverse=True):
        if _read(path).get("status") == "complete":
            return path.parent
    return None


def _palette():
    return np.asarray([tuple(int(value*255) for value in colorsys.hsv_to_rgb((s*.61803398875)%1, .72, .9))
                       for s in range(20)], dtype=np.uint8)


def _fmt(value):
    if value is None or (isinstance(value, (float, np.floating)) and not math.isfinite(value)):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.5f}"
    return html.escape(str(value))


def _table(frame: pd.DataFrame, columns=None, labels=None):
    columns = list(frame.columns) if columns is None else columns
    labels = columns if labels is None else labels
    heading = "".join(f"<th>{html.escape(str(label))}</th>" for label in labels)
    body = "".join("<tr>"+"".join(f"<td>{_fmt(row[column])}</td>" for column in columns)+"</tr>"
                   for row in frame.to_dict("records"))
    return f'<div class="scroll"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'


def _svg(title, body, width=1100, height=410):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{html.escape(title)}"><rect width="100%" height="100%" fill="white"/>'
            '<style>text{font-family:system-ui,sans-serif;fill:#243345;font-size:13px}.small{font-size:11px}</style>'
            f'<text x="24" y="27" style="font-size:18px;font-weight:600">{html.escape(title)}</text>{body}</svg>')


def _distribution_svg(frame, column, title, thresholds=()):
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
    finite = values[np.isfinite(values)]
    y0, y1, left, right = 62, 328, 54, 650
    content = []
    for tick in np.linspace(0, 1, 6):
        y = y1-tick*(y1-y0)
        content += [f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="#e0e7ed"/>',
                    f'<text x="18" y="{y+4}">{tick:.1f}</text>']
    for threshold, label in thresholds:
        y = y1-threshold*(y1-y0)
        content.append(f'<line x1="{left}" y1="{y}" x2="{right}" y2="{y}" stroke="{RED}" stroke-dasharray="6 4"/>')
        content.append(f'<text x="{left+5}" y="{y-7}" fill="{RED}" class="small">{html.escape(label)}</text>')
    for b, value in zip(frame.slot, values, strict=True):
        x = left+int(b)/99*(right-left)
        if np.isfinite(value):
            y = y1-float(value)*(y1-y0)
            content.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{BLUE}"><title>b{int(b):03d}: {value:.8f}</title></circle>')
        else:
            content.append(f'<text x="{x}" y="{y1+17}" fill="{RED}">×</text>')
    content.append(f'<text x="{left}" y="360">预登记槽 b=0…99；缺失值为 ×</text>')
    counts, edges = np.histogram(finite, bins=np.linspace(0, 1, 21))
    maximum = max(int(counts.max()) if len(counts) else 0, 1)
    for i, count in enumerate(counts):
        x = 730+i*16
        height = int(count)/maximum*240
        content.append(f'<rect x="{x}" y="{y1-height}" width="14" height="{height}" fill="{TEAL}"><title>{edges[i]:.2f}–{edges[i+1]:.2f}: {int(count)}</title></rect>')
    content.extend([f'<text x="730" y="360">0</text>', f'<text x="1033" y="360">1</text>',
                    f'<text x="730" y="54">分布；有效 n={len(finite)}</text>',
                    f'<text x="730" y="383">最大柱频数 {maximum}</text>'])
    return _svg(title, "".join(content))


def _patient_bar_svg(frame, title, series, threshold=None):
    patients = sorted(frame.patient_id.astype(str).unique())
    height = 110+len(patients)*58
    content = []
    for tick in np.linspace(0, 1, 6):
        x = 200+tick*780
        content += [f'<line x1="{x}" y1="65" x2="{x}" y2="{height-35}" stroke="#e0e7ed"/>',
                    f'<text x="{x-8}" y="{height-10}">{tick:.1f}</text>']
    if threshold is not None:
        x = 200+threshold*780
        content.append(f'<line x1="{x}" y1="65" x2="{x}" y2="{height-35}" stroke="{RED}" stroke-dasharray="6 4"/>')
    colors = [BLUE, TEAL, GOLD]
    for index, (key, label, variant) in enumerate(series):
        content.append(f'<rect x="{210+index*245}" y="42" width="11" height="11" fill="{colors[index%3]}"/>')
        content.append(f'<text x="{227+index*245}" y="52">{html.escape(label)}</text>')
        for row_index, patient in enumerate(patients):
            chosen = frame.loc[frame.patient_id.astype(str).eq(patient)]
            if variant is not None:
                chosen = chosen.loc[chosen.variant.eq(variant)]
            if len(chosen) != 1 or pd.isna(chosen[key].iloc[0]):
                continue
            value = float(chosen[key].iloc[0])
            y = 74+row_index*58+index*14
            content.append(f'<rect x="200" y="{y}" width="{max(0,value)*780}" height="11" fill="{colors[index%3]}"><title>{html.escape(patient)} {html.escape(label)}: {value:.8f}</title></rect>')
            content.append(f'<text x="{210+max(0,value)*780}" y="{y+10}" class="small">{value:.3f}</text>')
    for row_index, patient in enumerate(patients):
        content.append(f'<text x="16" y="{93+row_index*58}">{html.escape(patient)}</text>')
    return _svg(title, "".join(content), height=height)


def _geometry_svg(frame):
    roles = [("interior_pixels", "Interior", BLUE), ("interface_pixels", "Interface", TEAL),
             ("exclusion_multi_pixels", "多界面排除", GOLD), ("exclusion_outer_other_pixels", "外缘/其他排除", "#ccd3db")]
    content = []
    for k, (_, name, color) in enumerate(roles):
        content.append(f'<rect x="{200+k*210}" y="45" width="12" height="12" fill="{color}"/><text x="{219+k*210}" y="56">{name}</text>')
    for i, row in enumerate(frame.to_dict("records")):
        x, y = 200., 82+i*48
        content.append(f'<text x="16" y="{y+17}">{html.escape(row["patient_id"])}</text>')
        for field, name, color in roles:
            fraction = float(row[field])/float(row["pixel_count"])
            width = fraction*760
            content.append(f'<rect x="{x}" y="{y}" width="{width}" height="24" fill="{color}"><title>{name}: {fraction:.8f}</title></rect>')
            x += width
        core = (row["interior_pixels"]+row["interface_pixels"])/row["pixel_count"]
        content.append(f'<text x="974" y="{y+17}">Core {core:.2%}</text>')
    return _svg("固定六张原网格：100 µm 互斥几何面积组成", "".join(content), height=410)


def _state_maps(fixed):
    palette = _palette()
    images, source_rows = [], []
    for item in fixed.itertuples(index=False):
        root = _latest(c.RESULT/"spatial/baseline"/item.wsi_id)
        if root is None:
            return [], []
        patches = pd.read_parquet(root/"patch_region_mapping.parquet")
        rr = patches.global_grid_row.to_numpy(int)
        cc = patches.global_grid_column.to_numpy(int)
        rr, cc = rr-rr.min(), cc-cc.min()
        raster = np.full((int(rr.max())+1, int(cc.max())+1, 3), 245, dtype=np.uint8)
        if len(set(zip(rr, cc, strict=True))) != len(patches):
            raise ValueError("baseline visualization duplicated patch grid coordinates")
        raster[rr, cc] = palette[patches.final_global_state.to_numpy(int)]
        image = Image.fromarray(raster)
        scale = min(3., 640/image.width, 460/image.height)
        image = image.resize((max(1, round(image.width*scale)), max(1, round(image.height*scale))), resample=Image.Resampling.NEAREST)
        path = OUT/"maps"/f"{item.wsi_id}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        source_rows.append({"wsi_id": item.wsi_id, "role": item.role,
                            "source": str((root/"patch_region_mapping.parquet").relative_to(c.ROOT)),
                            "valid_patches": len(patches), "figure": str(path.relative_to(c.ROOT)),
                            "area_measurement_source": "registered exact 0.5um support tables; never this display"})
        images.append(f'<figure><figcaption>{html.escape(item.wsi_id)}<small>{html.escape(item.role)} · {len(patches):,} 有效 patches</small></figcaption>'
                      f'<img alt="{html.escape(item.wsi_id)} baseline numeric state map" src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"/></figure>')
    return images, source_rows


def _completed_spatial_table(kind, variants, wsis):
    rows = []
    for variant in variants:
        for wsi in wsis:
            root = _latest(c.RESULT/"spatial"/kind/variant/wsi)
            if root is None or not (root/"anchor_comparison.json").exists():
                return None
            value = _read(root/"anchor_comparison.json")
            rows.append({"variant": variant, **{field: value.get(field) for field in
                         ("patient_id", "wsi_id", "agreement", "coverage", "role_agreement",
                          "semantic_host_agreement", "common_core_host_agreement")},
                         "source": str((root/"anchor_comparison.json").relative_to(c.ROOT))})
    return pd.DataFrame(rows)


def make_visualizations():
    OUT.mkdir(parents=True, exist_ok=True)
    fixed = c.fixed_six()
    wsis = fixed.wsi_id.tolist()
    sections, generated, unavailable, tables = [], [], [], {}
    maps, source_rows = _state_maps(fixed)
    if maps:
        legend = "".join(f'<span><i style="background:rgb({r},{g},{b})"></i>S{s:02d}</span>'
                         for s, (r,g,b) in enumerate(_palette()))
        sections.append('<section><h2>固定六张原网格状态示意</h2><p>原候选 full seed11，状态编号采用资产内 0–19。每色块为一个有效 patch；图像仅作浏览，不显示 patch 内支持孔洞，也不用于面积或 100 µm 测量。</p>'
                        f'<div class="legend">{legend}</div><div class="mapgrid">{"".join(maps)}</div></section>')
        c.write_tsv(OUT/"baseline_map_sources.tsv", source_rows)
        generated.append("baseline_fixed6_maps")
    else:
        unavailable.append("baseline_fixed6_maps: six complete baseline outputs required")
    bootstrap_path = c.RESULT/"bootstrap/100_slot_fit_ledger.tsv"
    if bootstrap_path.exists():
        bootstrap = pd.read_csv(bootstrap_path, sep="\t")
        summary = _read(c.RESULT/"bootstrap/bootstrap_summary.json")
        if len(bootstrap) == 100:
            plots = []
            specs = [("ordinary_unweighted_ARI", "100 槽参考 ARI", [(0.70, "中位数门 .70；非逐槽门"), (0.50, "P10 门 .50；非逐槽门")]),
                     ("support_state_fraction", "100 槽：达到固定支持条件的状态比例", [(0.80, "逐槽状态比例门 .80")]),
                     ("supported_training_area", "100 槽：支持状态覆盖的患者均衡训练面积", [(0.90, "逐槽面积门 .90")]),
                     ("r_b", "100 槽：固定 E 合法匹配比例 r", [(0.80, "逐槽匹配比例门 .80")])]
            for column, title, thresholds in specs:
                svg = _distribution_svg(bootstrap, column, title, thresholds)
                (OUT/f"bootstrap_{column}.svg").write_text(svg, encoding="utf-8")
                plots.append(svg)
            sections.append('<section><h2>P356 患者 bootstrap：固定 100 槽</h2>'
                            '<p>所有扰动相对原 full seed11；未重选代表。ARI 为普通无权指标；支持与匹配固定分母为 100，失败贡献零。</p>'
                            f'<p><strong>成功 {summary["fit_successes"]}/100；ARI 中位数 {summary["ARI_median"]:.4f}，P10 {summary["ARI_P10"]:.4f}；'
                            f'支持 {summary["support_passes_denominator100"]}/100；匹配 {summary["matching_passes_denominator100"]}/100；R={summary["R_match_denominator100"]:.4f}。</strong></p>'
                            '<p class="warning">数值稳定性条件未全部通过。固定 E 的状态与参考面积分母保持登记值。</p>'
                            +"".join(plots)+'</section>')
            generated.append("bootstrap100_distributions")
    geometry = []
    for wsi in wsis:
        root = _latest(c.RESULT/"spatial/baseline"/wsi)
        if root is None:
            break
        geometry.append(_read(root/"geometry/geometry_summary.json"))
    if len(geometry) == 6:
        frame = pd.DataFrame(geometry).sort_values("patient_id")
        svg = _geometry_svg(frame)
        (OUT/"baseline_100um_geometry.svg").write_text(svg, encoding="utf-8")
        sections.append('<section><h2>100 µm 几何诊断</h2><p>来自完整 0.5 µm 有效支持的精确面积。Interior、Interface、多界面排除、外缘/其他排除互斥且守恒。Core 为 Interior + Interface。</p>'
                        '<p class="warning">Core 覆盖验收阈值未登记，仅作诊断。不能据此自行宣告完整空间或最终组织验收。</p>'+svg+'</section>')
        columns = ["patient_id", "pixel_count", "interior_pixels", "interface_pixels", "exclusion_multi_pixels", "exclusion_outer_other_pixels", "core_coverage"]
        c.write_tsv(OUT/"baseline_geometry_exact_metrics.tsv", frame[columns])
        generated.append("baseline100um_geometry")
    for kind, title in (("local_seed", "局部 seeds：冻结全局资产，固定六张完整支持锚点"),
                        ("global_diagnostic", "两槽全局重拟合：训练锁定映射，固定六张完整支持锚点")):
        frame = _completed_spatial_table(kind, ("seed023", "seed037"), wsis)
        if frame is None:
            unavailable.append(kind+": all12 complete spatial comparisons required")
            continue
        tables[kind] = frame
        c.write_tsv(OUT/f"{kind}_fixed6_exact_metrics.tsv", frame)
        svg = _patient_bar_svg(frame, title, [("agreement", "local seed23", "seed023"), ("agreement", "local seed37", "seed037")])
        role_svg = _patient_bar_svg(frame, "100 µm 几何角色稳定性；无新增阈值", [("role_agreement", "local seed23", "seed023"), ("role_agreement", "local seed37", "seed037")])
        (OUT/f"{kind}_agreement.svg").write_text(svg, encoding="utf-8")
        (OUT/f"{kind}_geometry_role.svg").write_text(role_svg, encoding="utf-8")
        sections.append('<section><h2>'+title+'</h2><p>本表评价 3 名训练患者 + 3 名旧参考患者，仅代表这六张；面积按完整支持锚点。局部状态ID不作跨字典比较。</p>'+svg+role_svg
                        +_table(frame, ["patient_id", "variant", "agreement", "coverage", "role_agreement", "common_core_host_agreement"],
                                ["患者", "扰动", "状态面积一致率", "共同覆盖", "几何角色一致率", "共同Core host一致率"])
                        +'</section>')
        generated.append(kind+"_fixed6")
    ref_rows = []
    for seed in (23, 37):
        root = _latest(c.RESULT/"frontend/global_diagnostic"/f"seed{seed:03d}")
        if root is None:
            break
        frame = pd.read_csv(root/"reference_patient_metrics.tsv", sep="\t")
        frame["variant"] = f"seed{seed:03d}"
        ref_rows.append(frame)
    if len(ref_rows) == 2:
        frame = pd.concat(ref_rows, ignore_index=True)
        c.write_tsv(OUT/"refit_all6_old_reference_positions.tsv", frame)
        svg = _patient_bar_svg(frame, "全局重拟合：6 名旧参考 / 52,896 固定位置", [("training_aligned_area_agreement", "local seed23", "seed023"), ("training_aligned_area_agreement", "local seed37", "seed037")])
        (OUT/"refit_fixed_reference_agreement.svg").write_text(svg, encoding="utf-8")
        sections.append('<section><h2>全局重拟合的固定参考评价</h2><p>6 名已暴露旧参考患者的 52,896 预定物理位置。此集合与上方固定六张空间面板不同。匹配只用训练物理patch交叠，参考集不重匹配。</p>'
                        +svg+_table(frame, ["patient_id", "variant", "positions", "ARI", "training_aligned_area_agreement"],
                                    ["旧参考患者", "扰动", "位置数", "无权ARI", "训练锁面积一致率"])+"</section>")
        generated.append("refit_old_reference6")
    shifts = _completed_spatial_table("shift", OFFSETS, wsis)
    if shifts is not None:
        labels = ["(56,0) µm", "(0,56) µm", "(56,56) µm"]
        c.write_tsv(OUT/"real_shift_fixed6_exact_metrics.tsv", shifts)
        plots = []
        for field, title, threshold in (("agreement", "真实半格平移：共同有效支持内状态一致率", .80),
                                         ("coverage", "真实半格平移：原网格全部支持锚点共同覆盖", .90),
                                         ("role_agreement", "真实半格平移：100 µm 几何角色稳定性", None)):
            svg = _patient_bar_svg(shifts, title, [(field, label, offset) for label, offset in zip(labels, OFFSETS, strict=True)], threshold)
            (OUT/f"real_shift_{field}.svg").write_text(svg, encoding="utf-8")
            plots.append(svg)
        sections.append('<section><h2>18 个真实偏移网格</h2><p>每种偏移六张WSI齐全后生成。新像素、新冻结UNI特征及局部K50；冻结全局状态编号直接比较。虚线是登记的每偏移患者等权总体门，逐患者并列表用于诊断。</p>'
                        +"".join(plots)+_table(shifts, ["patient_id", "variant", "agreement", "coverage", "role_agreement"])+"</section>")
        generated.append("real_shift18_exact_support")
    else:
        unavailable.append("real_shift18: complete18 exact-support spatial results required; no partial plot")
    index = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
             '<title>V16-3 固定候选验证浏览页</title><style>body{margin:0;background:#f1f4f7;color:#243345;font:15px/1.6 system-ui,sans-serif}main{max-width:1180px;margin:auto;padding:28px}h1{font-size:28px;margin-bottom:6px}h2{font-size:21px}section{background:white;padding:24px;margin:22px 0;border:1px solid #d9e1e8;border-radius:10px}p{max-width:1050px}.warning{color:#96423b}.mapgrid{display:grid;grid-template-columns:1fr 1fr;gap:16px}figure{margin:0;padding:12px;background:#fafbfc;border:1px solid #e4e8ed}figure img{display:block;max-width:100%;height:auto;margin:10px auto;image-rendering:pixelated}figcaption{font-weight:600;font-size:13px}small{display:block;font-weight:400;color:#637181}.legend{display:flex;flex-wrap:wrap;gap:9px;margin:12px 0;font-size:12px}.legend i{display:inline-block;width:12px;height:12px;margin-right:4px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:7px 9px;border-bottom:1px solid #e1e7ec;text-align:left}th{background:#f3f6f9;white-space:nowrap}svg{width:100%;height:auto}footer{color:#627386;font-size:13px}@media(max-width:700px){main{padding:12px}section{padding:14px}.mapgrid{grid-template-columns:1fr}}</style>'
             '<main><h1>ContextMotifSurv v1.6 · V16-3 固定候选验证</h1>'
             '<p>唯一候选：mean-only / within-WSI PCA32 / G20 / P356 / full seed11。</p>'
             '<p class="warning"><strong>固定六张空间面板不代表356人全部空间验收；颜色无病理语义。</strong>旧参考已暴露，确认6患者全部WSI仍封存。本页不构成最终组织验收、V16-4授权或OS结论。</p>'
             +"".join(sections)+f'<footer>生成于 {html.escape(c.now())}。浏览图可缩放/悬停查看数值；正式数值以来源精确表为准。所有位图/SVG内嵌，页面无需网络。未完成模块不绘制：{html.escape("；".join(unavailable) or "无")}。</footer></main></html>')
    (OUT/"index.html").write_text(index, encoding="utf-8")
    summary = {"UTC": c.now(), "index": str((OUT/"index.html").relative_to(c.ROOT)), "generated_modules": generated,
               "not_rendered_incomplete_modules": unavailable, "fixed_spatial_WSI": 6,
               "new_pixels": 0, "new_fits": 0, "area_metrics_from_exact_registered_tables": True,
               "patch_grid_images_are_visualization_only": True, "pathology_semantics_claimed": False}
    c.write_json(OUT/"visualization_summary.json", summary)
    return summary
