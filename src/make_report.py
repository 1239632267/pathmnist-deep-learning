"""Generate the 6-page project report as DOCX (PDF is produced from it with LibreOffice)."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .common import FIG_DIR, LOG_DIR, OUT_DIR, ROOT, TAB_DIR, load_json

REPORT_DIR = os.path.join(ROOT, "report")
DOCX_PATH = os.path.join(REPORT_DIR, "项目报告.docx")
PDF_PATH = os.path.join(REPORT_DIR, "项目报告.pdf")



def set_run(run, size=9.5, bold=False, color=None, east="宋体", latin="Times New Roman"):
    run.font.name = latin
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), east)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def add_para(doc, text="", size=9.5, bold=False, align=None, space_after=2, space_before=0, first_indent=None, color=None, keep_with_next=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    pf.line_spacing = 1.03
    if first_indent is not None:
        pf.first_line_indent = Cm(first_indent)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if keep_with_next:
        pf.keep_with_next = True
    add_rich(p, text, size=size, bold=bold, color=color)
    return p


def add_rich(p, text, size=9.5, bold=False, color=None):
    """Very small markup: **bold** segments."""
    parts = text.split("**")
    for i, seg in enumerate(parts):
        if not seg:
            continue
        r = p.add_run(seg)
        set_run(r, size=size, bold=(bold or i % 2 == 1), color=color)


def add_heading(doc, text, size=11.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(5)
    pf.space_after = Pt(2)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run(r, size=size, bold=True, color="1F3864", east="微软雅黑", latin="Arial")
    return p


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_table(doc, headers, rows, widths, font_size=7.5, header_color="D9E2F3"):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for j, h in enumerate(headers):
        c = table.rows[0].cells[j]
        c.text = ""
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        r = p.add_run(str(h))
        set_run(r, size=font_size, bold=True)
        shade(c, header_color)
    for row in rows:
        cells = table.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            r = p.add_run(str(v))
            set_run(r, size=font_size)
    for j, w in enumerate(widths):
        for row in table.rows:
            row.cells[j].width = Cm(w)
    # 尽量让整张表不跨页：行内禁止拆行，除最后一行外段落与下一行保持在一起
    for i, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        for tag in ("w:cantSplit",):
            el = OxmlElement(tag)
            trPr.append(el)
        if i < len(table.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    return table


def ensure_rgb_png(path: str) -> None:
    """Flatten any RGBA/transparent PNG to opaque RGB in place.

    Some PDF export/viewer pipelines mishandle alpha or SMask and show
    green blocks; RGB PNGs are safe in both Word and LibreOffice exports.
    """
    from PIL import Image

    im = Image.open(path)
    if im.mode == "RGB":
        return
    bg = Image.new("RGB", im.size, (255, 255, 255))
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
    else:
        bg.paste(im.convert("RGB"))
    bg.save(path, format="PNG", optimize=True)


def add_figure(doc, filename, width_cm, caption=None):
    fig_path = os.path.join(FIG_DIR, filename)
    ensure_rgb_png(fig_path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(2)
    run = p.add_run()
    run.add_picture(fig_path, width=Cm(width_cm))
    if caption:
        cp = add_para(doc, caption, size=8, align="center", space_after=4, color="444444")
    return p


def pct(x):
    return f"{100 * x:.2f}%"


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    comp = load_json(os.path.join(TAB_DIR, "comparison.json"))
    comp_by = {r["run_name"]: r for r in comp}
    m5 = load_json(os.path.join(LOG_DIR, "m5_reject_analysis.json"))
    c5_data = load_json(os.path.join(LOG_DIR, "c5_analysis.json"))
    c5 = c5_data["occlusion"]["summary"]
    c5_scan = c5_data["occlusion"]["spatial_scan"]
    d1 = load_json(os.path.join(LOG_DIR, "d1_showcase.json"))
    d3 = load_json(os.path.join(LOG_DIR, "d3_showcase.json"))
    info = load_json(os.path.join(TAB_DIR, "dataset_info.json"))
    subset = load_json(os.path.join(TAB_DIR, "t5_label_subset.json"))
    ssl = load_json(os.path.join(LOG_DIR, "t5_ssl_result.json"))
    class_names = ["脂肪组织", "背景", "碎片", "淋巴细胞", "黏液", "平滑肌", "正常结肠黏膜", "癌相关基质", "结直肠腺癌上皮"]
    runs = ("mlp_m5", "cnn_c5", "transformer_t5", "transformer_t5_scratch")
    eval_data = {run: load_json(os.path.join(LOG_DIR, f"{run}_eval.json")) for run in runs}
    recall = {}
    with open(os.path.join(TAB_DIR, "per_class_recall.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            recall[(r["run_name"], int(r["class_id"]))] = float(r["recall"])
    with open(os.path.join(LOG_DIR, "t5_ssl.csv"), encoding="utf-8") as f:
        ssl_first_mse = float(next(csv.DictReader(f))["masked_mse"])

    def f4(x):
        return f"{x:.4f}"

    def pp(x):
        return f"{100 * x:+.2f} 个百分点"

    def top_confusions(run, k=3):
        cm = eval_data[run]["test"]["confusion_matrix"]
        pairs = sorted(((cm[i][j], i, j) for i in range(9) for j in range(9) if i != j), reverse=True)[:k]
        return "、".join(f"{class_names[i]}→{class_names[j]} {n} 例" for n, i, j in pairs)

    mlp, cnn, t5, scratch = (comp_by[r] for r in runs)
    ssl_time = ssl["training_time_s"]
    m5_threshold = m5["primary"]["threshold_selected_on_val"]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(1.45)
    sec.left_margin = sec.right_margin = Cm(1.65)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(9.5)
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    style.paragraph_format.space_after = Pt(2)
    style.paragraph_format.line_spacing = 1.03

    # ---------------- title ----------------
    p = add_para(doc, "基于 MedMNIST 的模型设计与对比实验", size=15, bold=True, align="center", space_after=1, color="1F3864")
    p = add_para(doc, "PathMNIST 组织病理图像分类：MLP、CNN 与 ViT 的设计、对比与操作展示", size=11.5, bold=True, align="center", space_after=3, color="1F3864")
    add_para(doc, "深度学习课程期末报告　日期：2026-12-17　场景：MLP M5｜CNN C5｜Transformer T5　展示：D1+D3", size=9, align="center", space_after=4)
    add_para(doc,
             "**抽取记录**：随机种子 2412805（固定），候选列表按说明顺序为 pathmnist, chestmnist, dermamnist, octmnist, pneumoniamnist, retinamnist, breastmnist, bloodmnist, tissuemnist, organamnist, organcmnist, organsmnist；"
             "抽取代码 random.Random(2412805).choice(candidates) 得到 **pathmnist（索引 0）**，记录见 outputs/tables/draw_record.json。完整代码、日志、图表见项目压缩包 dl_final/。",
             size=8.8, align="justify", space_after=3)

    # ---------------- 1 dataset ----------------
    add_heading(doc, "1　所选数据集子集介绍")
    add_para(doc,
             "PathMNIST 来自 MedMNIST v2 轻量医学图像基准（Yang et al., Scientific Data 2023），原始数据为 Kather et al.（PLoS Medicine 2019）的 TCGA 结肠癌 H&E 染色组织病理切片 patch，影像模态为**彩色组织病理学显微镜图像**。"
             "任务为 9 类单标签多分类，输入 28×28×3 RGB；样本共 107,180 幅（train 89,996 / val 10,004 / test 7,180）。9 个标签含义：0 脂肪组织、1 背景、2 碎片、3 淋巴细胞、4 黏液、5 平滑肌、6 正常结肠黏膜、7 癌相关基质、8 结直肠腺癌上皮。"
             "图 1(a) 为训练集每类固定取一个样本，图 1(b) 为三份数据的类别分布；训练集类别数 7,886（正常黏膜）至 12,885（腺癌上皮），存在中等不平衡。",
             align="justify")
    add_figure(doc, "dataset_samples.png", 17.2)
    add_figure(doc, "class_distribution.png", 17.0,
               caption="图 1　PathMNIST 数据示例与类别分布。(a) 每类一个固定训练样本（28×28×3）；(b) train（n=89,996）、val（n=10,004）与 test（n=7,180）的类别计数；数据事实来自 medmnist.INFO 与实际数组统计（outputs/tables/class_counts.csv）。")
    add_para(doc,
             "**场景适配**：M5 中多类组织成分在 28×28 低分辨率下外观接近且类别不平衡，单次高置信错误代价较大，适合在 MLP 上加入低置信拒判与人工复核；"
             "C5 中背景/黏膜/碎片等区域在 patch 中占比较大，CNN 可能学习边缘与背景捷径，适合做 Grad-CAM 与区域遮挡审查；"
             "T5 拥有 89,996 幅无标签训练图像，可做掩码块重建自监督预训练，再以 10% 标签微调，检验标签效率。",
             align="justify")

    # ---------------- 2 split ----------------
    add_heading(doc, "2　训练/验证/测试划分与防泄漏")
    add_para(doc,
             "直接使用 MedMNIST 官方 split（medmnist.PathMNIST(split=...)，代码见 src/data.py 的 load_medmnist；由 src/draw_dataset.py 导出统计表），未重新切分。"
             "表 1 列出样本数、比例与用途；归一化（逐通道均值/方差）**仅在训练集**计算，见 outputs/tables/normalization.json：均值 [0.7405, 0.5330, 0.7058]、标准差 [0.1237, 0.1768, 0.1244]（[0,1] 像素尺度），验证/测试只复用。"
             "数据增强仅作用于训练 batch：随机水平翻转 p=0.5 + 随机旋转 ±10°（src/data.py 的 augment_batch）。PathMNIST 为 H&E 组织病理 patch，近似具有方向不敏感性，轻度翻转/旋转用于保持标签语义；验证/测试不增强，也未做重采样。"
             "检查点按验证集 Accuracy 逐 epoch 选最优并保存最佳权重；M5 拒判阈值**只在验证集**确定；训练超参数在训练前一次性固定（依据见第 3 节）；测试集不参与模型、超参数或阈值选择，仅用于配置固定后的最终评估。"
             "T5 标签子集用 numpy.random.default_rng(2412805).choice(89996, 9000, replace=False) 排序抽取，使用 9,000 幅（10.00%），索引与各类计数见 outputs/tables/t5_label_indices_frac10.npy/.csv 与 t5_label_subset.json；预训练微调与从零对照使用同一子集。",
             align="justify", size=9.2)
    add_table(doc,
              ["划分", "样本数", "占总样本比例", "用途"],
              [["train", "89,996", "83.97%", "参数更新；仅此处拟合归一化统计与做数据增强"],
               ["val", "10,004", "9.33%", "逐 epoch 选最佳检查点；M5 拒判阈值选择"],
               ["test", "7,180", "6.70%", "所有方案固定后仅做最终评估，不参与调参/选阈值"]],
              [1.5, 1.8, 2.3, 12.0], font_size=7.8)
    add_para(doc, "表 1　官方划分与用途（比例四舍五入；来源 outputs/tables/split_summary.csv）", size=8, align="center", color="444444", space_after=3)

    # ---------------- 3 models ----------------
    add_heading(doc, "3　三类模型设计、训练与对照实验")
    add_para(doc,
             "**MLP（M5）**：输入展平 28×28×3=2,352 维 → Linear 512 → 256 → 128（每层 ReLU + Dropout 0.2）→ 9 类 logits；参数量 1,370,121。CrossEntropy，AdamW（lr=1×10⁻³，weight decay=1×10⁻⁴），余弦退火，15 epoch，batch 256。"
             "**CNN（C5）**：VGG 风格小网络，conv3×3(3→32)+BN+ReLU 两层 → MaxPool（28→14）→ conv3×3(32→64) 两层 → MaxPool（14→7）→ conv3×3(64→128)+BN+ReLU（Grad-CAM 层 features[14]）→ 全局平均池化 → Linear(128→9)；参数量 141,225；20 epoch，batch 128，其余优化器同 MLP、lr=1×10⁻³。"
             "**Transformer/ViT（T5）**：PatchEmbed 4×4 卷积（步长 4）得 7×7=49 个 patch（每块 48 维）→ 线性嵌入到 96 维；加 1 个可学习 [CLS] token，共 **50 个 token**；加入可学习位置编码 50×96；2 层 TransformerEncoder、**4 个注意力头**、FFN 维 192、dropout 0.1；[CLS] 经 Linear(96→9) 分类；参数量 160,233。输入 token 数、嵌入维度、头数、层数与位置编码如前述。"
             f"T5 先做无标签预训练（MaskedPatchAE）：随机掩码 50%（49 patch 中约 25 个）不送入编码器，编码器 2 层/96 维/4 头，解码器 1 层/64 维/4 头，对掩码 patch 的 4×4×3=48 个像素值做 MSE 重建（仅用训练集 89,996 幅、不用标签）；20 epoch，batch 256，lr=1.5×10⁻⁴，weight decay 0.05，余弦退火，参数量 205,456，耗时 {ssl_time:.1f} s，masked MSE 从 {ssl_first_mse:.4f} 降至 {ssl['final_masked_mse']:.4f}。"
             "随后把 patch_embed、pos_embed 与编码器权重迁移到分类 ViT，新增分类头；微调 15 epoch，batch 128，lr=5×10⁻⁴，weight decay 0.05，仅用 9,000 幅有标签图像；对照实验为同结构、同子集、同超参、同种子从零训练的 ViT（无预训练）。所有实验种子 seed=2412805，最优权重见 checkpoints/*_best.pt。",
             align="justify", size=9.2)
    add_para(doc,
             "**超参数确定与选择依据**：所有超参数在正式训练前参照常用小规模图像分类配置及 8 GB 显存预算一次性设定并写入 configs/*.json（初始提交 7211ca8 后未再修改）：三类分类器均采用 AdamW + 余弦退火；MLP/CNN 取 lr=1×10⁻³、weight decay=1×10⁻⁴，ViT 微调取 lr=5×10⁻⁴、weight decay=0.05，MAE 预训练取 lr=1.5×10⁻⁴、weight decay=0.05；batch size/epoch 为 MLP 256/15、CNN 128/20、ViT 128/15、MAE 256/20。未进行超参数网格搜索或依据测试集调参；每个 epoch 仅按验证集 Accuracy 选最佳检查点，M5 拒判阈值只在验证集确定，测试集不参与模型、超参数或阈值选择，仅用于配置固定后的最终评估。",
             align="justify", size=9.0)
    add_para(doc,
             "**统一监督目标与指标**：MLP、CNN 与 ViT 的监督分类均输出 9 类 logits，并采用 CrossEntropyLoss 作为训练损失；Accuracy 衡量整体正确率，macro-F1 对 9 类 F1 等权平均以反映类别不平衡下的分类表现，macro ROC-AUC 对 9 类 one-vs-rest AUC 等权平均以衡量概率排序能力。",
             align="justify", size=9.0)
    add_table(doc,
              ["模型/场景", "输入条件", "训练数据", "最优 epoch", "验证 Accuracy", "测试 Accuracy", "测试 macro-F1", "测试 macro-AUC", "参数量", "训练耗时 / 额外预训练"],
              [[f"MLP / M5", "28×28×3 RGB", "89,996", str(comp_by["mlp_m5"]["最佳epoch"]), f'{comp_by["mlp_m5"]["验证集Accuracy"]:.4f}', f'{comp_by["mlp_m5"]["Accuracy"]:.4f}', f'{comp_by["mlp_m5"]["macro-F1"]:.4f}', f'{comp_by["mlp_m5"]["macro ROC-AUC (OvR)"]:.4f}', "1,370,121", f'{comp_by["mlp_m5"]["训练耗时(s)"]:.1f} s / 无'],
               ["CNN / C5", "28×28×3 RGB", "89,996", str(comp_by["cnn_c5"]["最佳epoch"]), f'{comp_by["cnn_c5"]["验证集Accuracy"]:.4f}', f'{comp_by["cnn_c5"]["Accuracy"]:.4f}', f'{comp_by["cnn_c5"]["macro-F1"]:.4f}', f'{comp_by["cnn_c5"]["macro ROC-AUC (OvR)"]:.4f}', "141,225", f'{comp_by["cnn_c5"]["训练耗时(s)"]:.1f} s / 无'],
                ["ViT / T5（MAE 预训练）", "28×28×3 RGB", "9,000（10%）", str(comp_by["transformer_t5"]["最佳epoch"]), f'{comp_by["transformer_t5"]["验证集Accuracy"]:.4f}', f'{comp_by["transformer_t5"]["Accuracy"]:.4f}', f'{comp_by["transformer_t5"]["macro-F1"]:.4f}', f'{comp_by["transformer_t5"]["macro ROC-AUC (OvR)"]:.4f}', "160,233", f'{comp_by["transformer_t5"]["训练耗时(s)"]:.1f} s / {ssl_time:.1f} s'],
               ["ViT / T5 对照（从零）", "28×28×3 RGB", "9,000（10%）", str(comp_by["transformer_t5_scratch"]["最佳epoch"]), f'{comp_by["transformer_t5_scratch"]["验证集Accuracy"]:.4f}', f'{comp_by["transformer_t5_scratch"]["Accuracy"]:.4f}', f'{comp_by["transformer_t5_scratch"]["macro-F1"]:.4f}', f'{comp_by["transformer_t5_scratch"]["macro ROC-AUC (OvR)"]:.4f}', "160,233", f'{comp_by["transformer_t5_scratch"]["训练耗时(s)"]:.1f} s / 无']],
              [2.35, 1.45, 1.55, 0.95, 1.5, 1.5, 1.6, 1.65, 1.5, 2.3], font_size=7.0)
    add_para(doc, f"表 2　三类模型与对照组的统一测试比较。指标均在官方 test 上计算（n=7,180）：Accuracy、macro-F1（9 类 F1 等权平均）、macro ROC-AUC（9 类 one-vs-rest AUC 等权平均，使用 softmax 概率；测试集每类均有正负样本，无需特殊处理）。输入条件列均为 28×28×3 RGB、按训练集逐通道均值/方差归一化；“训练耗时”仅含该分类器训练阶段（RTX 4060 Laptop 8GB），T5 额外预训练 {ssl_time:.1f} s。复现见 configs/*.json、outputs/logs/*_result.json。", size=7.8, align="justify", color="444444", space_after=3)
    add_figure(doc, "training_curves_compact.png", 17.4,
               caption="图 2　各方案训练/验证曲线（a 训练 loss、b 验证 loss、c 训练 Accuracy、d 验证 Accuracy；同一官方 val，不参与训练）。完整版本（另含验证集 macro-F1 与 T5 预训练 masked MSE）见 outputs/figures/training_curves_full.png，逐 epoch 日志见 outputs/logs/*.csv。")

    # ---------------- 4 comparison & analysis ----------------
    add_heading(doc, "4　性能差异、错误与局限分析")
    gains = sorted(((recall[("transformer_t5", c)] - recall[("transformer_t5_scratch", c)], c) for c in range(9)), reverse=True)[:2]
    gain_text = "、".join(f"“{class_names[c]}”召回率 {recall[('transformer_t5', c)]:.3f} vs {recall[('transformer_t5_scratch', c)]:.3f}" for _, c in gains)
    add_para(doc,
             f"**总体差异**：CNN（141K 参数，约 MLP 的 1/10）测试 Accuracy {f4(cnn['Accuracy'])}、macro-F1 {f4(cnn['macro-F1'])}，均为最高；共享卷积核契合组织纹理的局部平移不变性。"
             f"MLP 全量数据反而最低（{f4(mlp['Accuracy'])}/{f4(mlp['macro-F1'])}），说明展平像素难以利用局部空间结构；但其 macro-AUC 仍达 {f4(mlp['macro ROC-AUC (OvR)'])}，概率排序信息与硬分类精度存在落差。"
             f"ViT 仅用 10% 标签（9,000 幅）即达 {f4(t5['Accuracy'])}/{f4(t5['macro-F1'])}，显著高于全量 MLP、低于全量 CNN；AUC {f4(t5['macro ROC-AUC (OvR)'])} 接近 CNN 的 {f4(cnn['macro ROC-AUC (OvR)'])}。"
             f"**T5 对照实验**：预训练 vs 从零训练，验证 Accuracy {f4(t5['验证集Accuracy'])} vs {f4(scratch['验证集Accuracy'])} 几乎相同，测试 Accuracy {f4(t5['Accuracy'])} vs {f4(scratch['Accuracy'])}（{pp(t5['Accuracy'] - scratch['Accuracy'])}），macro-F1 {f4(t5['macro-F1'])} vs {f4(scratch['macro-F1'])}（{pp(t5['macro-F1'] - scratch['macro-F1'])}），macro-AUC {f4(t5['macro ROC-AUC (OvR)'])} vs {f4(scratch['macro ROC-AUC (OvR)'])}。"
             f"MAE 的收益主要体现在少数类召回，如{gain_text}，而总体准确率差异较小，说明小模型/10% 标签下预训练对少数类更有价值，且单一随机种子下测试准确率差异不宜过度解读。",
             align="justify", size=9.2)
    add_figure(doc, "confusion_matrices.png", 16.2,
               caption="图 3　测试集行归一化混淆矩阵（每行真实类别，格内为样本数；格内数字为混淆计数，颜色为按真实类归一化后的比例）。类别名缩写：脂肪/背景/碎片/淋巴/黏液/平滑肌/正常黏膜/基质/腺癌上皮。")
    min_classes = {run: min(range(9), key=lambda c: recall[(run, c)]) for run in runs}
    run_labels = {"mlp_m5": "MLP", "cnn_c5": "CNN", "transformer_t5": "ViT+MAE", "transformer_t5_scratch": "从零"}
    if len(set(min_classes.values())) == 1:
        mc = next(iter(min_classes.values()))
        min_text = f"所有模型对“{class_names[mc]}”召回最低（MLP {recall[('mlp_m5', mc)]:.2f}、CNN {recall[('cnn_c5', mc)]:.2f}、ViT+MAE {recall[('transformer_t5', mc)]:.2f}、从零 {recall[('transformer_t5_scratch', mc)]:.2f}）"
    else:
        min_text = "各模型召回最低的类别为" + "、".join(f"{run_labels[r]}“{class_names[min_classes[r]]}”{recall[(r, min_classes[r])]:.2f}" for r in runs)
    add_para(doc,
             f"**错误结构**：{min_text}，28×28 下核浆细节丢失、与平滑肌/碎片外观接近是主因。"
             f"CNN 主要混淆：{top_confusions('cnn_c5')}；MLP 主要混淆：{top_confusions('mlp_m5')}；ViT+MAE：{top_confusions('transformer_t5')}；从零 ViT：{top_confusions('transformer_t5_scratch')}。"
             f"**验证-测试差距与局限**：所有模型验证 Accuracy 明显高于测试（CNN {f4(cnn['验证集Accuracy'])}→{f4(cnn['Accuracy'])}、MLP {f4(mlp['验证集Accuracy'])}→{f4(mlp['Accuracy'])}、ViT+MAE {f4(t5['验证集Accuracy'])}→{f4(t5['Accuracy'])}），提示官方 test 与 train/val 存在分布偏移；因此阈值/超参绝不能用测试集选择。"
             f"M5 拒判阈值在验证集按保留样本错误率≤5% 选定为 {m5['primary']['threshold_selected_on_val']:.4f}，验证集覆盖率 {pct(m5['primary']['val']['coverage'])}、保留错误率 {pct(m5['primary']['val']['retained_error_rate'])}、拒判比例 {pct(m5['primary']['val']['rejection_rate'])}；同一阈值用于测试集时覆盖率 {pct(m5['primary']['test']['coverage'])}、保留错误率升至 {pct(m5['primary']['test']['retained_error_rate'])}、拒判比例 {pct(m5['primary']['test']['rejection_rate'])}、保留样本准确率 {pct(m5['primary']['test']['retained_accuracy'])}（完整测试集 Accuracy {f4(mlp['Accuracy'])} 仍按统一表报告）。"
             f"10% 目标阈值 {m5['thresholds']['target_10pct']['threshold_selected_on_val']:.4f} 时测试覆盖率 {pct(m5['thresholds']['target_10pct']['test']['coverage'])}、保留错误率 {pct(m5['thresholds']['target_10pct']['test']['retained_error_rate'])}。"
             f"**C5 区域遮挡审查**（预定义区域、30 个正确测试样本，填充归一化 0=训练均值）：中心 8×8（{pct(c5['center_8x8']['area_fraction'])} 像素）翻转 {c5['center_8x8']['n_flip']}/{c5['center_8x8']['n']}={pct(c5['center_8x8']['flip_rate'])}，目标类概率平均下降 {c5['center_8x8']['mean_prob_drop_of_predicted_class']:.3f}；边缘 4px 整圈（{pct(c5['border_4px']['area_fraction'])} 像素）翻转 {c5['border_4px']['n_flip']}/{c5['border_4px']['n']}={pct(c5['border_4px']['flip_rate'])}，目标类概率平均下降 {c5['border_4px']['mean_prob_drop_of_predicted_class']:.3f}。两者遮挡面积不同，不宜直接比较；补充等面积对照：四角各 4×4（共 {c5['corners_4x4x4']['area_px']} 像素）翻转 {c5['corners_4x4x4']['n_flip']}/{c5['corners_4x4x4']['n']}，四角各 8×8（共 {c5['corners_8x8x4']['area_px']} 像素）翻转 {c5['corners_8x8x4']['n_flip']}/{c5['corners_8x8x4']['n']}；8×8 遮挡在 {c5_scan['positions']} 个位置滑动，翻转 {c5_scan['n_flip_min']}–{c5_scan['n_flip_max']}/{c5['center_8x8']['n']}。翻转率随遮挡面积增大，等面积下未显示边缘位置更敏感，不能据此证明模型依赖边界/背景；遮挡也会改变输入分布，需结合 Grad-CAM（图 5）。"
             "其他局限：单种子、无置信区间；测试仅 7,180 幅；ViT 仅 2 层/96 维（容量受限）；未做多中心外部验证。",
             align="justify", size=9.0)

    # ---------------- 5 showcases ----------------
    add_heading(doc, "5　两种网络操作展示：D1 + D3")
    add_para(doc,
             f"**D1 单幅图像预测与概率展示（MLP M5）**：从官方 test（7,180 幅，保存顺序见 outputs/predictions/mlp_m5_test.npz）选取固定 4 幅图像，步骤：读取 uint8 图像 → /255 → 逐通道训练集均值/方差归一化（不增强）→ 展平 2,352 维 → 加载 checkpoints/mlp_m5_best.pt → 前向得到 9 类 logits → softmax → argmax 与置信度 → 按验证集阈值 {m5_threshold:.4f} 决定保留/拒判。"
             "图 4 上行为原图与真实/预测标签，下行为 9 类概率条形图（红色为预测类，虚线为拒判阈值）。"
             f"**低置信案例**（索引 {d1['samples'][1]['sample_index']}，真实={d1['samples'][1]['true_label']}，预测={d1['samples'][1]['pred_label']}，置信度 {d1['samples'][1]['confidence']:.3f}）：预测正确但概率低于阈值，被拒判转人工复核，体现拒判机制对不确定样本的拦截。"
             f"**错误案例**（索引 {d1['samples'][2]['sample_index']}，真实={d1['samples'][2]['true_label']}，预测={d1['samples'][2]['pred_label']}，置信度 {d1['samples'][2]['confidence']:.3f}）：碎片与背景在 28×28 下纹理相近，模型高置信分错；另一个错误案例（索引 {d1['samples'][3]['sample_index']}，真实={d1['samples'][3]['true_label']}，预测={d1['samples'][3]['pred_label']}，置信度 {d1['samples'][3]['confidence']:.3f}）置信度较低而被拒判。"
             "可复现代码：src/showcase_d1.py；概率与决策记录 outputs/logs/d1_showcase.json。",
             align="justify", size=9.0)
    add_figure(doc, "d1_prediction_probabilities.png", 17.2,
               caption=f"图 4　D1 单幅图像预测与概率展示（MLP M5；上：原图/真实/预测/决策，下：9 类 softmax 概率条形图，橙色虚线为验证集选定拒判阈值 {m5_threshold:.4f}）。标签编号：0 脂肪、1 背景、2 碎片、3 淋巴细胞、4 黏液、5 平滑肌、6 正常黏膜、7 基质、8 腺癌上皮。")
    add_para(doc,
             "**D3 Grad-CAM 显著性（CNN C5）**：对测试集固定 4 例（含正确与错误预测，见 outputs/logs/d3_showcase.json）指定目标类别为模型预测类别（分析预测依据而非仅看真类），目标层为最后一层卷积 features[14]（128×7×7）。"
             "方法：前向并保存该层激活 A（7×7×128）；对目标类 logit 反向传播得到梯度 G；对每个通道在空间维求平均得到权重 α_c=mean(G_c)；计算 ReLU(Σ_c α_c A_c)，再在空间维做 min-max 归一化到 [0,1]，双线性上采样到 28×28；叠加图为 0.5×原图 + 0.5×jet 伪彩。"
             "图 5 三行依次为原图、Grad-CAM 热力图与叠加图。"
             f"正确案例（索引 {d3['samples'][0]['sample_index']} 真实/预测 {d3['samples'][0]['true_label']}/{d3['samples'][0]['pred_label']}，置信度 {d3['samples'][0]['confidence']:.3f}；索引 {d3['samples'][1]['sample_index']} {d3['samples'][1]['true_label']}/{d3['samples'][1]['pred_label']}，置信度 {d3['samples'][1]['confidence']:.3f}）热区落在组织纹理与细胞密集区；错误案例（索引 {d3['samples'][2]['sample_index']} 真实/预测 {d3['samples'][2]['true_label']}/{d3['samples'][2]['pred_label']}，置信度 {d3['samples'][2]['confidence']:.3f}；索引 {d3['samples'][3]['sample_index']} {d3['samples'][3]['true_label']}/{d3['samples'][3]['pred_label']}，置信度 {d3['samples'][3]['confidence']:.3f}）高响应区集中在高对比度碎片/边缘结构，与其错误预测一致。"
             "**局限**：Grad-CAM 是梯度加权激活的粗分辨率可视化（7×7 上采样），只反映模型对预测类的响应，不能证明找到了真实病灶；叠加色块也受伪彩与归一化影响。结合 4 节区域遮挡审查，等面积对照未显示边缘位置更敏感，不能据此认定模型依赖背景；但遮挡扰动提示预测对输入分布变化敏感，部署前仍需背景去偏与外部验证。可复现代码：src/showcase_d3.py（Grad-CAM 函数见 src/visualize.py）。",
             align="justify", size=9.0)
    add_figure(doc, "d3_gradcam.png", 14.6,
               caption="图 5　D3 CNN Grad-CAM 显著性（4 例：左两列为正确预测，右两列为错误预测；三行：原图/Grad-CAM/叠加；目标类别=预测类别，层=features[14]，ReLU 后 min-max 归一化）。")

    # ---------------- 6 conclusion / reproduction ----------------
    add_heading(doc, "6　结论、复现与引用")
    add_para(doc,
             f"**结论**：在本数据与预算下，小 CNN（141K 参数）在 Accuracy、macro-F1 与耗时之间最优；MLP 即使参数量最大、数据全量，泛化仍明显较弱，但概率排序（AUC）可用，配合拒判可把 {pct(m5['primary']['test']['coverage'])} 覆盖率上的保留准确率提升到 {pct(m5['primary']['test']['retained_accuracy'])}（代价是验证集阈值在分布偏移下无法保持 5% 目标错误率）；"
             f"ViT 用 10% 标签加 {ssl_time:.1f} s 无标签预训练即可超过全量 MLP，MAE 预训练主要改善 macro-F1（{pp(t5['macro-F1'] - scratch['macro-F1'])}）与稀有类召回，总体 Accuracy 增益有限；Grad-CAM/区域遮挡审查提醒不能仅凭热力图声称病灶定位，等面积对照未发现边缘位置更敏感，背景依赖证据有限。",
             align="justify", size=9.2)
    add_para(doc,
             "**复现**：环境 Python 3.12.14、PyTorch 2.5.1+cu124、torchvision 0.20.1+cu124、medmnist 3.0.2、NumPy 2.5.5、scikit-learn 1.10.0、Matplotlib 3.11.2、python-docx 1.2.0（完整清单 requirements.txt；GPU RTX 4060 Laptop 8GB，CUDA 可用）。"
             "项目根目录 dl_final/，依次运行："
             "（1）数据与记录：python -m src.draw_dataset；"
             "（2）三类模型训练：python -m src.train_classifier --config configs/mlp_m5.json；--config configs/cnn_c5.json；python -m src.train_ssl --config configs/t5_ssl.json；--config configs/transformer_t5.json；--config configs/transformer_t5_scratch.json；"
             "（3）测试评估：python -m src.evaluate --config <cfg> --split both；"
             "（4）分析与展示：python -m src.analyze_m5、analyze_c5、showcase_d1、showcase_d3；"
             "（5）汇总与报告：python -m src.compare_results、make_report。"
             "环境安装见 README.md 第 2 节；数据首次运行自动下载到 data/（不随仓库提交；src/data.py 的 load_medmnist 默认 download=True 并自动创建 data/）。完整训练/验证曲线另见 outputs/figures/training_curves_full.png 与 ssl_pretrain_curve.png。模型配置 configs/*.json、逐 epoch 日志 outputs/logs/*.csv 与结果 JSON、权重 checkpoints/*_best.pt、逐样本预测 outputs/predictions/*.npz 均可与表 2、图 2–5 一一对应；本报告为 report/项目报告.pdf。",
             align="justify", size=8.8)
    add_para(doc,
             "**AI 使用说明**：AI 主要用于环境与命令排查、代码接口建议、图表/报告文字组织与排版；所有代码在本机实际运行，所有指标、图与日志均由仓库脚本生成并可复现，AI 未替代实验，也未编造数据。",
             size=8.8, align="justify")
    add_para(doc,
             "**参考文献**：[1] Yang J. et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data, 2023. "
             "[2] Kather J. N. et al. Predicting survival from colorectal cancer histology slides using deep learning. PLoS Medicine, 2019. "
             "[3] Selvaraju R. R. et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV, 2017. "
             "[4] He K. et al. Masked Autoencoders Are Scalable Vision Learners. CVPR, 2022. "
             "代码/数据来源：MedMNIST 官方仓库与 API（medmnist 3.0.2）、PyTorch、scikit-learn、Matplotlib。",
             size=8.4, align="justify", space_after=0)

    # ---------------- appendix ----------------
    add_heading(doc, "附录 A　补充图表与逐类召回")
    add_para(doc,
             "本附录补充正文未展开的 M5 风险-覆盖率曲线、逐类测试召回率、C5 Grad-CAM 示例与数据增强示例；全部取自 outputs/ 与 checkpoints/ 中已发生的实验，未引入新的训练或数据。",
             align="justify", size=8.8)
    add_figure(doc, "m5_risk_coverage.png", 13.5,
               caption=f"图 A1　M5 风险-覆盖率曲线（左）与测试最大 softmax 概率分布（右）；阈值 {m5_threshold:.4f} 由验证集选定。")
    rows = []
    for cid, cname in enumerate(class_names):
        rows.append([f"{cid} {cname}"] + [f"{recall[(run, cid)]:.3f}" for run in ("mlp_m5", "cnn_c5", "transformer_t5", "transformer_t5_scratch")])
    add_table(doc, ["类别", "MLP M5", "CNN C5", "ViT T5（MAE）", "ViT T5（从零）"], rows,
              [5.0, 2.6, 2.6, 3.2, 3.2], font_size=7.0)
    add_para(doc, "表 A1　各类测试召回率（Recall；来源 outputs/tables/per_class_recall.csv）。", size=8, align="center", color="444444", space_after=3)
    add_figure(doc, "c5_gradcam.png", 7.4,
               caption="图 A2　C5 Grad-CAM 补充示例（2 例正确、1 例错误）；四行依次为原图、热力图、叠加图与中心 8×8 遮挡图像。")
    add_figure(doc, "augmentation_demo.png", 11.5,
               caption="图 A3　训练集增强示例（翻转 p=0.5、旋转 ±10°）；PathMNIST patch 近似方向不敏感，用于保持标签语义，仅训练使用。")

    # flatten every figure in outputs/figures (including package-only curves)
    for fn in sorted(os.listdir(FIG_DIR)):
        if fn.lower().endswith(".png"):
            ensure_rgb_png(os.path.join(FIG_DIR, fn))

    doc.save(DOCX_PATH)
    print(f"saved {DOCX_PATH}")
    # try to convert to PDF with LibreOffice if absent from report dir
    soffice = shutil.which("soffice") or r"C:\Program Files\LibreOffice\program\soffice.exe"
    if os.path.exists(soffice):
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", REPORT_DIR, DOCX_PATH], check=False)
    else:
        print("LibreOffice not found; convert DOCX to PDF separately")


if __name__ == "__main__":
    main()
