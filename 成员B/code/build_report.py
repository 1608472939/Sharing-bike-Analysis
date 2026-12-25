from pathlib import Path
import sys
from datetime import date

# 使用运行时自带的 python-docx 生成报告。
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

B = Path(__file__).resolve().parents[1]
R = B / "results"
OUT = R / "成员B_计数回归分析.docx"
FONT = "Microsoft YaHei"
TEAL = RGBColor(0x14, 0x5B, 0x66)
DARK = RGBColor(0x1F, 0x35, 0x3A)
GREY = RGBColor(0x5A, 0x69, 0x6B)
ORANGE = RGBColor(0xB5, 0x50, 0x23)

overdispersion = pd.read_csv(R / "过散布诊断.csv")
validation = pd.read_csv(R / "模型比较_验证集.csv")
lrt = pd.read_csv(R / "嵌套模型检验.csv")
final_stats = pd.read_csv(R / "最终拟合优度.csv")
test_metrics = pd.read_csv(R / "最终测试集指标.csv")
coefs = pd.read_csv(R / "系数表_宽表.csv")
residual = pd.read_csv(R / "残差诊断.csv")
test_sens = pd.read_csv(R / "测试期敏感性.csv")
adjusted = pd.read_csv(R / "调整后小时预测.csv")
group_path = R / "组间系数差异.csv"
if not group_path.exists():
    raise FileNotFoundError(
        "缺少 results/组间系数差异.csv；请先按 README 第 6 节依次运行 "
        "train_regression.py 和 group_difference.py，再运行 build_report.py。"
    )
group_diff = pd.read_csv(group_path)


def set_run_font(run, size=10.5, bold=None, color=None, italic=None, name=FONT):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_style_font(style, size=10.5, bold=False, color=DARK):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = color
    style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), FONT)


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")
    tc_pr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for key, value in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = tc_mar.find(qn(f"w:{key}"))
        if node is None:
            node = OxmlElement(f"w:{key}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def add_table(headers, rows, col_widths=None, font_size=8.6, header_fill="145B66"):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    # 跨页时重复表头，并避免单行被拆开。
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(text))
        set_run_font(run, size=font_size, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        shade(hdr[i], header_fill)
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_margins(hdr[i])
    for row in rows:
        new_row = table.add_row()
        cant_split = OxmlElement("w:cantSplit")
        new_row._tr.get_or_add_trPr().append(cant_split)
        cells = new_row.cells
        for i, text in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(text))
            set_run_font(run, size=font_size, color=DARK)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cells[i])
    if col_widths:
        for row in table.rows:
            for i, width in enumerate(col_widths):
                row.cells[i].width = Cm(width)
    return table


def add_caption(text):
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(7)
    run = p.add_run(text)
    set_run_font(run, size=8.8, color=GREY, italic=True)


def add_figure(filename, caption, width=16.2):
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run()
    run.add_picture(str(R / filename), width=Cm(width))
    add_caption(caption)


def add_body(text, bold_lead=None):
    p = document.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.35
    if bold_lead:
        run = p.add_run(bold_lead)
        set_run_font(run, size=10.5, bold=True, color=TEAL)
    run = p.add_run(text)
    set_run_font(run, size=10.5, color=DARK)
    return p


def add_bullet(text, bold_lead=None):
    p = document.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.28
    if bold_lead:
        run = p.add_run(bold_lead)
        set_run_font(run, size=10.5, bold=True, color=TEAL)
    run = p.add_run(text)
    set_run_font(run, size=10.5, color=DARK)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("刘昊诺 · 共享单车小时需求计数回归　｜　")
    set_run_font(run, size=8, color=GREY)
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    for node in (fld_begin, instr, fld_sep, text, fld_end):
        run._r.append(node)
    set_run_font(run, size=8, color=GREY)


def fmt(value, digits=2):
    return f"{value:,.{digits}f}"


document = Document()
section = document.sections[0]
section.page_width = Cm(21.0)
section.page_height = Cm(29.7)
section.top_margin = Cm(2.1)
section.bottom_margin = Cm(1.9)
section.left_margin = Cm(2.1)
section.right_margin = Cm(2.1)
section.different_first_page_header_footer = True
add_page_number_footer(section)

styles = document.styles
set_style_font(styles["Normal"], size=10.5)
for style_name, size in [
    ("Title", 24),
    ("Heading 1", 16),
    ("Heading 2", 12.5),
    ("Heading 3", 11),
]:
    try:
        set_style_font(styles[style_name], size=size, bold=True, color=TEAL)
    except KeyError:
        pass

# ---------------- 封面 ----------------
p = document.add_paragraph()
p.paragraph_format.space_before = Pt(80)
p.paragraph_format.space_after = Pt(8)
p.alignment = WD_ALIGN_PARAGRAPH.LEFT
run = p.add_run("共享单车小时租赁需求的\n计数回归")
set_run_font(run, size=28, bold=True, color=TEAL)

p = document.add_paragraph()
p.paragraph_format.space_before = Pt(4)
p.paragraph_format.space_after = Pt(20)
run = p.add_run("刘昊诺｜回归模型分册")
set_run_font(run, size=16, bold=True, color=DARK)

p = document.add_paragraph()
p.paragraph_format.space_before = Pt(2)
p.paragraph_format.space_after = Pt(2)
run = p.add_run("casual 与 registered 两套负二项回归 · 诊断 · 嵌套比较 · 预测评估")
set_run_font(run, size=11, color=GREY)

# 细线
p = document.add_paragraph()
p.paragraph_format.space_before = Pt(24)
p.paragraph_format.space_after = Pt(24)
p_pr = p._p.get_or_add_pPr()
p_bdr = OxmlElement("w:pBdr")
bottom = OxmlElement("w:bottom")
bottom.set(qn("w:val"), "single")
bottom.set(qn("w:sz"), "10")
bottom.set(qn("w:space"), "1")
bottom.set(qn("w:color"), "145B66")
p_bdr.append(bottom)
p_pr.append(p_bdr)

meta = [
    ("课程", "统计分析与建模（2026 春季）· 期末项目"),
    ("数据", "UCI Bike Sharing，Washington, D.C.，2011–2012 小时记录"),
    ("样本", "17,379 个小时观测；训练/验证/测试 13,003 / 2,208 / 2,168"),
    ("模型", "Poisson 诊断 → NB2；M0/M1/M2 嵌套比较；HAC(24，按观测顺序) 标准误"),
    ("代码", "本模块的 code/train_regression.py；结果在 results/"),
    ("日期", date.today().strftime("%Y 年 %m 月 %d 日")),
]
for key, value in meta:
    p = document.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(f"{key}　")
    set_run_font(run, size=10, bold=True, color=TEAL)
    run = p.add_run(value)
    set_run_font(run, size=10, color=DARK)

p = document.add_paragraph()
p.paragraph_format.space_before = Pt(40)
run = p.add_run("说明：本分册为小组报告中的回归模块草稿，可直接并入总报告。所有数值由随附脚本在本工作区数据上运行生成；统计结论为观察性数据的调整关联，不宜直接作因果解释。")
set_run_font(run, size=8.5, color=GREY, italic=True)
document.add_page_break()

# ---------------- 摘要 ----------------
document.add_heading("摘要", level=1)
add_body(
    "本模块把每小时散客（casual）与注册用户（registered）的租赁次数分别作为响应变量，建立对数链接的负二项回归。"
    "原始泊松模型的 Pearson χ²/自由度在训练集上最高达到 89.25，说明存在严重过散布；改用 NB2 后该比值降到约 0.85–1.18。"
    "模型从“日历—气象主效应”逐步加入钟点固定效应，再加入“工作日×钟点”交互，嵌套似然比检验和 AIC 都支持最全的 M2。"
    "控制年份、月份、工作日、节假日、天气、温湿度与风速后，雨雪天气使散客和注册用户的小时租赁量分别降至晴天的约 52.8% 和 62.3%；"
    "归一化气温每升高 0.1，分别提高约 27.8% 和 9.4%。采用配对 HAC 标准误的 Wald 检验显示，"
    "雨雪与气温的组间 IRR 比值 95% CI 均不含 1；注册用户的“工作日×钟点”交互项带来的 AIC 改善更大。"
)
add_body(
    "最终模型在训练+验证集（15,211 小时）上拟合，测试期不参与参数估计。测试 R² 为散客 0.792、注册用户 0.835；"
    "测试 MAE 为 11.66 和 41.95。模型仍有小时级序列相关，主表使用按观测顺序 24 阶滞后的 Newey–West HAC(24) 标准误；"
    "对 2012 年末注册用户的均值存在一定高估，说明年份趋势、异常天气和供给变化仍是重要局限。"
    "需要披露：开发过程中曾查看测试集上的 M1/M2 对照，测试期并非完全盲测，最终测试指标可能略有探索性乐观偏差。"
)
add_body(
    "本分册的结构：第 1 节交代数据与切分；第 2 节给出模型和估计；第 3 节做过散布与嵌套比较；"
    "第 4 节解释系数和调整后小时曲线；第 5 节给出测试评估；第 6 节讨论诊断、局限与尹佳玮、李昂的衔接。"
)

# ---------------- 1 数据 ----------------
document.add_heading("1　数据、样本与切分", level=1)
add_body(
    "研究对象是 Washington, D.C. Capital Bikeshare 2011–2012 年的小时租赁记录。原始小时表包含 17,379 行，"
    "每行是一小时的租赁聚合，不是单个用户或单次出行。数据来自 UCI Machine Learning Repository（DOI: 10.24432/C5W894），"
    "原始说明指定引用 Fanaee-T 与 Gama（2013）。"
)
add_body(
    "尹佳玮已完成清洗：17,379 行无缺失、日期—小时键唯一、casual+registered=cnt 逐行成立；"
    "逐日汇总与官方 day.csv 的 731 天全部对账通过。按名义小时网格有 165 个未记录小时，尹佳玮保留真实观测、没有填零；"
    "另有 22 条湿度为零的记录，尹佳玮用 humidity_zero 标记。本模块直接使用尹佳玮的清洗表，不重新定义样本。"
)
add_body(
    "时间切分与李昂完全一致：训练 2011-01-01 至 2012-06-30（13,003 小时），验证 2012-07-01 至 2012-09-30（2,208 小时），"
    "测试 2012-10-01 至 2012-12-31（2,168 小时）。最终模型在训练+验证上重拟合，测试期不参与参数估计；"
    "但开发中曾查看测试集上的 M1/M2 对照，因此测试期不是完全盲测，具体披露见 3.3 节。"
)

document.add_heading("1.1　变量口径", level=2)
add_bullet("响应变量：casual 与 registered 的小时租赁次数，分别建模；不使用 cnt 作为回归响应，避免与两个分项重复。", "响应变量：")
add_bullet("年份（yr）与月份：保留 2011/2012 和 1–12 月；月份固定效应捕捉季节，故不再同时放 season，避免重叠。", "日历变量：")
add_bullet("工作日、节假日：工作日定义为非节假日的周一至周五；同时保留 holiday，避免把节假日混入普通周末。", "日型变量：")
add_bullet("天气：原始 weathersit=3/4 合并为“雨雪”，1=晴或少云，2=雾或多云。4 类只有 3 个小时，单独设类不稳定。", "天气：")
add_bullet("气象：temp、hum、windspeed 均为 UCI 归一化值；模型里乘以 10，系数解释为归一化值增加 0.1。温度与体感温度高度相关，只保留 temp。", "气象：")
add_bullet("humidity_zero：22 条湿度为零记录的标记；主模型保留标记，附录报告剔除后的敏感性。", "数据质量：")

# ---------------- 2 方法 ----------------
document.add_heading("2　模型设定与估计", level=1)
add_body(
    "设 Y_i 为第 i 个小时的租赁次数。采用对数链接的负二项回归（NB2）：log E(Y_i)=x_i'β，"
    "Var(Y_i)=μ_i+αμ_i²。与泊松相比，NB2 允许方差随均值的平方增长，适合处理“均值越大、离散越大”的小时计数。"
)
add_body(
    "α 用 profile likelihood 估计：在 0.02–5 的对数网格上做一维有界搜索，每个 α 下用 IRLS 估计 β；"
    "这等价于对 (β, α) 联合最大化似然。β 的标准误主表采用 Newey–West HAC(24)；这里的 24 是"
    "按观测顺序的 24 阶滞后，不是精确的 24 个自然小时。缺时会拉长部分滞后对应的实际时间，"
    "因此按时间戳精确配对的 1 小时、24 小时残差相关另见第 6 节。长表同时报告按日期聚类的标准误。"
    "点估计不受协方差选择影响。"
)
add_body("三个嵌套模型：")
add_table(
    ["模型", "设定", "参数数"],
    [
        ["M0", "年份 + 月份 + 工作日 + 节假日 + 天气 + 温/湿/风 + 零湿度标记", "21"],
        ["M1", "M0 + 钟点固定效应（0 时为基准）", "44"],
        ["M2", "M1 + 工作日×钟点交互", "67"],
    ],
    col_widths=[1.5, 12.4, 2.0],
)
add_caption("表 1　三个嵌套模型。参考类别：1 月、0 时、晴/少云、非工作日、非节假日、2011 年。")
add_body(
    "选择规则：先用泊松模型检查过散布；若过散布严重，则用 NB2 做推断和比较。模型选择以 AIC/BIC、嵌套似然比和验证集 MAE 为主，"
    "同时报告验证 RMSE 的例外。最终两套目标都用 M2，保证系数可以并排比较。"
)

# ---------------- 3 过散布和模型比较 ----------------
document.add_heading("3　过散布诊断与嵌套比较", level=1)
document.add_heading("3.1　泊松模型为什么不够", level=2)
add_body(
    "在训练集上，泊松模型的 Pearson χ²/自由度最高的是注册用户 M0：89.25。这个比值远大于 1，意味着若仍用泊松标准误，"
    "系数显著性会被高估。加入钟点与交互后泊松比值下降，但 M2 仍有 7.14（散客）和 9.71（注册用户）。"
    "NB2 的 Pearson 比值降到 0.85–1.18，接近 1；α 在 0.089–0.931 之间，且模型越完整 α 越小，说明钟点和交互吸收了一部分过度变异。"
)
add_figure("01_过散布对比.png", "图 1　训练集 Pearson χ²/自由度：泊松 vs NB2。对数纵轴；虚线为 1。")
rows = []
for _, r in overdispersion.iterrows():
    rows.append([
        r["target_name"],
        r["model"],
        f"{r['poisson_pearson_df']:.2f}",
        f"{r['pearson_df']:.2f}",
        f"{r['alpha']:.3f}",
    ])
add_table(
    ["目标", "模型", "泊松 Pearson/df", "NB2 Pearson/df", "NB2 α"],
    rows,
    col_widths=[2.2, 1.4, 3.5, 3.5, 2.0],
)
add_caption("表 2　训练集过散布诊断。Pearson/df 越接近 1，说明方差假设越可接受；NB2 的 α 由 profile likelihood 估计。")

document.add_heading("3.2　钟点和交互是否值得保留", level=2)
add_body(
    "用嵌套似然比检验比较 M0→M1（加入 23 个钟点虚拟变量）和 M1→M2（加入 23 个工作日本×钟点交互）。"
    "泊松和 NB2 的 LR 都极显著（p<0.001），且 NB2 的 AIC 在每一步都明显下降。"
)
rows = []
for _, r in lrt.iterrows():
    rows.append([
        r["target_name"],
        r["comparison"],
        str(int(r["df"])),
        f"{r['poisson_LR']:,.1f}",
        f"{r['nb_LR']:,.1f}",
        f"{r['delta_aic_nb']:,.1f}",
    ])
add_table(
    ["目标", "比较", "df", "泊松 LR", "NB2 LR", "ΔAIC (NB2)"],
    rows,
    col_widths=[2.2, 2.1, 1.0, 3.6, 3.3, 2.6],
)
add_caption("表 3　嵌套似然比检验。ΔAIC 为较小模型减较大模型，正数表示较大模型更好。")
add_body(
    "需要区分统计显著与预测增量：交互项对注册用户的 AIC 改善为 12,716，对散客为 1,893；"
    "对注册用户，验证 R² 从 0.580 升到 0.826，而对散客，验证 R² 从 0.420 降到 0.227（验证 RMSE 也从 44.67 升到 51.61）。"
    "这说明“交互显著”和“交互在每个验证指标上都更好”不是同一件事；最终仍选 M2，是因为它的 AIC/BIC、验证 MAE 更好，"
    "而且两个目标使用同一结构更便于解释。"
)

document.add_heading("3.3　验证集表现与最终选择", level=2)
rows = []
for _, r in validation.iterrows():
    rows.append([
        r["target_name"],
        r["model"],
        f"{r['val_mae']:.2f}",
        f"{r['val_rmse']:.2f}",
        f"{r['val_r2']:.3f}",
        f"{r['aic']:,.0f}",
    ])
add_table(
    ["目标", "模型", "验证 MAE", "验证 RMSE", "验证 R²", "AIC"],
    rows,
    col_widths=[2.2, 1.2, 2.8, 2.9, 2.4, 3.0],
)
add_caption("表 4　验证集比较（模型只在训练集上拟合，验证集不参与参数估计）。")
add_body(
    "最终两套模型均为 M2。按实际选模过程，依据是训练集的 AIC/BIC、嵌套似然比和验证集 MAE；"
    "验证 RMSE 在散客上略差于 M1，这一例外已保留在表 4 与正文中，没有隐藏。"
)
add_body(
    "测试集披露：在开发阶段，除了训练集 AIC/BIC 和验证集指标，我也曾查看测试集上 M1 与 M2 的误差对照，"
    "因此测试集并非完全盲测。最终提交的 5.1 节测试表比较的是同一 M2 公式下的泊松与 NB2，并不用于在 M1/M2 之间选模；"
    "但测试期指标仍可能带有一定的探索性乐观偏差，应作为该时间段的参考，而不是无偏的泛化承诺。"
)

# ---------------- 4 系数和小时曲线 ----------------
document.add_heading("4　最终模型：系数与小时模式", level=1)
add_body(
    "最终 M2 在 15,211 条训练+验证记录上拟合：散客 α=0.221，注册用户 α=0.0845；"
    "拟合期 Pearson/df 为 1.19 和 1.09；相对仅截距 NB 模型的 pseudo R² 为 0.212 和 0.219。"
    "pseudo R² 不能和 OLS 的 R² 直接比较，只表示相对常数模型的对数似然改善比例。"
)
add_figure(
    "02_核心系数森林图.png",
    "图 2　核心系数 IRR（95% CI，按观测顺序 24 阶滞后的 HAC 标准误）。对数横轴；虚线为 1。",
    width=13.0,
)
add_body(
    "雨雪是最强的天气变量：散客 IRR=0.528（95% CI 0.485–0.575），注册用户 0.623（0.591–0.656）；"
    "雾/多云也有较小但显著的下降。点估计上，散客对雨雪更敏感（IRR 更低），气温的 IRR 也更高："
    "散客每 +0.1 为 1.278（1.234–1.323），注册用户为 1.094（1.076–1.113）。"
    "两套模型是分别拟合的；合并后补充的正式组间系数差异检验见 4.2，不能仅凭两组各自显著推断组间差异。"
    "这些仍是调整关联而非因果效应。"
)
# 核心系数表
key_terms = [
    ("yr", "2012 年（对比 2011）"),
    ("holiday", "节假日（对比非节假日）"),
    ("C(weather3)[T.2]", "雾/多云（对比晴/少云）"),
    ("C(weather3)[T.3]", "雨雪（对比晴/少云）"),
    ("temp10", "气温 +0.1"),
    ("hum10", "湿度 +0.1"),
    ("wind10", "风速 +0.1"),
    ("humidity_zero", "湿度为零标记"),
]
rows = []
for term, label in key_terms:
    r = coefs[coefs["term"] == term].iloc[0]
    rows.append([
        label,
        f"{r['casual_IRR']:.3f}（{r['casual_CI_low']:.3f}–{r['casual_CI_high']:.3f}）",
        f"{r['registered_IRR']:.3f}（{r['registered_CI_low']:.3f}–{r['registered_CI_high']:.3f}）",
    ])
add_table(
    ["变量", "散客 IRR（95% CI）", "注册用户 IRR（95% CI）"],
    rows,
    col_widths=[4.6, 6.0, 6.0],
    font_size=8.4,
)
add_caption("表 5　最终 M2 的核心系数。IRR=exp(β)，表示其他变量不变时，该变量变化对应的期望次数乘数；标准误按观测顺序 24 阶滞后的 HAC(24)。")
add_body(
    "阅读表 5 时，雨雪、气温等 IRR 可以并排比较大小，但两套模型是分别拟合的；"
    "正式的组间差异检验见 4.2，宽表中的 IRR 比值只是描述性对比。"
)
add_body(
    "年份 IRR 为散客 1.400（1.331–1.471）、注册用户 1.713（1.666–1.761）。这不能被直接解释为“自然增长”："
    "它可能包含系统扩张、用户增长、记录覆盖等未观测因素。节假日对散客显著为负（0.807），对注册用户不显著（0.942，p≈0.44）。"
    "湿度为零标记的 IRR 很小，但这些记录集中在同一天，可能代表数据异常或极端天气，不能作因果解读。"
)

document.add_heading("4.1　调整后小时曲线", level=2)
add_body(
    "为把系数变成可读的小时模式，固定 2012 年 6 月、晴天、非节假日、气温=0.50、湿度=0.63、风速=0.19（均为中心化前的全样本均值附近），"
    "只在 0–23 时和工作日/非工作日之间变化。图 3 是模型预测的条件均值，不是原始观测均值。"
)
add_figure("03_调整后小时曲线.png", "图 3　调整后小时曲线。参考情景：2012 年 6 月、晴天、非节假日、气象取全样本均值。")
# peaks
peak_rows = []
for target in ["casual", "registered"]:
    for work, work_label in [(0, "非工作日"), (1, "工作日")]:
        sub = adjusted[(adjusted.target == target) & (adjusted.work == work)]
        row = sub.loc[sub["pred"].idxmax()]
        peak_rows.append(
            [
                "散客" if target == "casual" else "注册用户",
                work_label,
                f"{int(row['hour'])} 时",
                f"{row['pred']:.1f}",
            ]
        )
add_table(
    ["目标", "日型", "峰值时刻", "调整后峰值（次/小时）"],
    peak_rows,
    col_widths=[3.0, 3.1, 3.0, 6.0],
)
add_caption("表 6　调整后小时曲线的峰值。参考情景见图 3；不是原始均值。")
add_body(
    "注册用户工作日 8 时和 17 时的调整后峰值约为 673 和 611，非工作日 12 时约为 321；"
    "散客非工作日 14 时约为 145，工作日 17 时约为 53。与尹佳玮的描述图相比，双峰方向和峰值时段一致；"
    "数值不同是因为刘昊诺控制了月份、年份、天气和气象。尹佳玮的原始均值适合回答“数据里看到什么”，刘昊诺的调整曲线适合回答“控制这些因素后，日型差异还剩多少”。"
)

document.add_page_break()
document.add_heading("4.2　组间系数差异检验（合并后补充）", level=2)
add_body(
    "刘昊诺的最初交付只并排比较了两套 M2 的 IRR；合并后，按组长在最终报告表 9 和附录 B 中采用的口径补充了正式检验。"
    "这里固定两组各自的 NB2 离散参数 alpha，使用刘昊诺的最终 M2 系数；用观测信息矩阵的逆乘逐小时得分得到影响函数，"
    "按时间戳对齐两组影响函数后相减，再用 Bartlett 权重估计系数差的长期方差。主结果按观测顺序取 24 阶，"
    "稳健性按 168 阶；最后用 z = Δβ / SE_HAC 做双侧 Wald 检验，因此这是采用配对 HAC 标准误的 Wald 检验。"
)
group_rows = []
for _, r in group_diff.iterrows():
    group_rows.append(
        [
            r["因素"],
            f"{r['散客IRR']:.3f}",
            f"{r['注册IRR']:.3f}",
            f"{r['IRR比值_散客除以注册']:.3f}",
            f"[{r['CI下限_HAC24']:.3f}, {r['CI上限_HAC24']:.3f}]",
            f"[{r['CI下限_HAC168']:.3f}, {r['CI上限_HAC168']:.3f}]",
            f"{r['p_HAC24']:.2g}",
        ]
    )
add_table(
    ["因素", "散客 IRR", "注册 IRR", "组间比值", "95% CI（24 阶）", "95% CI（168 阶）", "p（24 阶）"],
    group_rows,
    col_widths=[3.2, 1.8, 1.8, 1.8, 3.6, 3.6, 1.8],
    font_size=8.0,
)
add_caption("表 7　合并后补充的组间系数差异检验。组间 IRR 比值=散客 IRR÷注册用户 IRR；HAC 的 24、168 均为按观测顺序的滞后阶数。")
add_body(
    "雨雪和气温的组间比值 95% CI 均不含 1，且 168 阶稳健性区间同样不含 1：雨雪组间比为 0.848，"
    "表示散客的雨雪 IRR 显著低于注册用户；气温组间比为 1.168，表示散客的气温 IRR 显著更高。"
    "该检验固定 alpha 并条件于最终 M2，未计入选模与 alpha 估计的不确定性；HAC(24) 的“24 阶”是按观测顺序的 24 个行滞后，"
    "不是精确的 24 个自然小时（缺时影响见第 6 节）。复算脚本为 code/group_difference.py，输出 results/组间系数差异.csv。"
)

# ---------------- 5 评估 ----------------
document.add_heading("5　测试期评估", level=1)
add_body(
    "测试期是 2012 年第四季度。最终模型只在训练+验证上拟合，测试期不参与参数估计；"
    "本表比较同一 M2 公式下的泊松与 NB2，不用于 M1/M2 选模。开发中曾查看测试集上的 M1/M2 对照，"
    "这一非完全盲测的披露见 3.3 节。"
)
rows = []
for _, r in test_metrics.iterrows():
    rows.append([
        r["target_name"],
        r["family"],
        f"{r['test_mae']:.2f}",
        f"{r['test_rmse']:.2f}",
        f"{r['test_r2']:.3f}",
        f"{r['test_bias']:+.2f}",
    ])
add_table(
    ["目标", "模型", "测试 MAE", "测试 RMSE", "测试 R²", "偏差（预测−实际）"],
    rows,
    col_widths=[2.2, 1.5, 2.8, 2.8, 2.3, 4.2],
    font_size=8.4,
)
add_caption("表 8　测试期指标。偏差为所有小时的预测均值减实际均值。")
add_body(
    "散客的 NB2 在测试期优于泊松：R²=0.792（泊松 0.774），MAE=11.66（12.62）。注册用户的两种模型点预测几乎相同"
    "（NB2 R²=0.835、RMSE=71.49；泊松 R²=0.835、RMSE=71.44），但泊松标准误不可用，NB2 的价值主要是正确推断和 AIC/BIC。"
    "测试期注册用户平均高估 18.81 次/小时（约 10%），提示年份趋势和年末需求变化没有被完全捕捉。"
)
add_figure(
    "04_测试期日强度.png",
    "图 4　测试期日均小时租赁量。灰带为 2012-10-29/30 观测不完整日，日强度按有效观测小时计算；这两天未连入折线。",
    width=14.0,
)
add_body(
    "测试期有 40 个缺失小时，其中 10 月 29 日只有 1 小时、10 月 30 日只有 11 小时，均处于异常风暴期。"
    "日强度图按有效观测小时求均值并剔除不完整日的连线，避免把“只观测到 1 小时”读成需求骤降。"
    "剔除这两天后的测试 R² 为散客 0.7922、注册用户 0.8390，结论不变。"
)

# ---------------- 6 诊断 ----------------
document.add_heading("6　诊断、局限与可改进方向", level=1)
add_figure("05_残差QQ图.png", "图 5　NB2 随机分位残差 QQ 图（拟合期）。尾部有少量偏离，说明仍有未建模的异质性。")
rows = []
for _, r in residual.iterrows():
    rows.append([
        r["target"],
        f"{r['mean']:.3f}",
        f"{r['sd']:.3f}",
        f"{r['row_lag1_acf']:.2f}",
        f"{r['row_lag24_acf']:.2f}",
        f"{r['clock_lag24_acf']:.2f}",
    ])
add_table(
    ["目标", "均值", "标准差", "行 lag-1", "行 lag-24", "精确 24 小时"],
    rows,
    col_widths=[2.7, 2.3, 2.3, 2.9, 2.9, 3.2],
)
add_caption("表 9　拟合期随机分位残差。前两个 ACF 按观测顺序取滞后，最后一列按时间戳精确配对 t 与 t−24h。")
add_bullet("小时序列相关明显：按观测顺序的 lag-1 为 0.51/0.63，lag-24 为 0.24/0.27；按时间戳精确配对的 24 小时 ACF 为 0.25/0.27。普通 MLE 标准误偏小；主表用按观测顺序的 HAC(24)，按日期聚类的结果也保存在长表中，核心结论一致。", "推断：")
add_bullet("HAC(24) 是“按观测顺序取 24 阶滞后”，不是精确的 24 个自然小时。拟合期 15,211 行产生 15,187 对相隔 24 行的记录，其中 1,580 对的实际时间间隔不等于 24 小时；按时间戳精确配对的 24 小时残差有 15,079 对。缺时会使部分行滞后跨越超过一天，解读 HAC 的 24 阶时应保留这一限定。", "滞后单位：")
add_bullet("HAC 只修正标准误，不改变点预测；若要做单小时区间预测，应使用块 bootstrap、AR 残差模型或状态空间模型，不能把条件均值直接当作精确承诺。", "预测：")
add_bullet("观测是小时聚合，缺少唯一用户、出行目的、起终点、站点供给（空车/满车）等信息；不能估计促销转化率，也不能据此判断某个站点是否缺车。", "识别：")
add_bullet("4.2 采用配对 HAC 标准误的 Wald 检验支持“散客的雨雪 IRR 更低、气温 IRR 更高”的组间差异；该检验固定两组 alpha 并条件于最终 M2，未计入选模和 alpha 估计的不确定性，且 HAC(24) 的 24 是按观测顺序的行滞后。", "组间比较：")
add_bullet("开发中查看过测试集的 M1/M2 对照；虽然最终选模依据是训练集 AIC/BIC 和验证集指标，测试期仍非完全盲测，测试指标可能有探索性乐观偏差。", "测试集：")
add_bullet("年份、天气、节假日与未观测因素相关；IRR 是调整关联。要评估促销、调度或政策，需要随机对照、准实验或更细的站点级数据。", "因果：")
add_bullet("M2 仍有轻微过散布（Pearson 1.19/1.09），QQ 图尾部也有偏离；可以继续试工作日×天气、年份×季节、站点/时段随机效应，但要注意过拟合和解释成本。", "模型：")
add_bullet("天气是 UCI 同期观测，实际部署应换成可获得的天气预报；若用预报变量，需重新评估预测误差。", "部署：")

# ---------------- 7 接口 ----------------
document.add_heading("7　与尹佳玮、李昂的衔接", level=1)
add_body(
    "尹佳玮负责数据与探索图，李昂负责分类模型与原型。本模块的样本、天气合并、参考类别和时间切分与两人对齐；"
    "刘昊诺不修改尹佳玮的清洗表，也不改李昂的分类标签或阈值。"
)
add_bullet("提供图 1–5 和并排系数表；图 2 可用于“控制变量后的天气/温度证据”，图 3 可与尹佳玮的原始小时曲线并排。", "给尹佳玮：")
add_bullet("提供 results/原型导入_系数表.csv（UTF-8、无 BOM、变量名不含英文逗号）与 results/模型参数.json；李昂当前页面的 loadTable 可直接显示 CSV，若要做次数预测页，建议从 JSON 取公式和系数。", "给李昂：")
add_bullet("4.2 的组间检验与最终报告表 9、附录 B 使用同一口径；复算结果在 results/组间系数差异.csv，供全组在附录 A 注明归属。", "组间检验：")
add_bullet("刘昊诺的 NB2 期望次数与李昂的逻辑回归概率不是同一个模型；可按 timestamp 对齐展示，但不要用刘昊诺的系数改李昂的阈值。", "边界：")
add_body(
    "合并建议：在 member-b 分支提交，只修改刘昊诺负责的回归目录；PR 里让尹佳玮核对图的口径、李昂核对导入表。"
    "详细接口、R 备选方案和 Git 命令见本目录下的协作与接口.md。"
)

# ---------------- 8 复现与输出 ----------------
document.add_heading("8　复现与输出", level=1)
add_body(
    "刘昊诺的回归模块按以下顺序运行：train_regression.py 生成模型结果，group_difference.py 生成组间检验结果，"
    "build_report.py 读取前两份结果重生成 Word/PDF 分册。后一步依赖前一步的输出，不能跳过中间步骤。"
)
add_bullet(
    "生成过散布诊断、模型比较、嵌套检验、最终拟合优度、测试指标、长/宽系数表、全样本与测试预测、"
    "调整后小时预测、敏感性分析和残差诊断；同时生成 模型参数.json。",
    "train_regression.py：",
)
add_bullet(
    "读取 模型参数.json 与 全样本预测.csv；先检查两组 alpha 为有限正数、且按 target/model 唯一匹配 最终拟合优度.csv，"
    "再按时间戳核对实际值和重算预测值，最后生成 组间系数差异.csv 与 组间系数差异_元数据.json。"
    "alpha、数据、参数或预测文件不匹配时在写文件前报错，不覆盖旧结果。",
    "group_difference.py：",
)
add_bullet(
    "只负责把前两份分析脚本已生成的结果排版为 Word 分册，不重新拟合模型；PDF 由 Word 分册导出。"
    "完整命令和依赖见 README 第 6 节。",
    "build_report.py：",
)

# ---------------- 9 AI 说明 ----------------
document.add_heading("9　AI 使用说明", level=1)
add_body(
    "AI 辅助了 Python 代码编写、图表/表格整理和本分册文字初稿。所有模型数值均由 code/train_regression.py 在本项目的 UCI 小时数据上实际运行生成，"
    "没有手工填写或篡改结果。小组提交前应统一语言、引用格式、分工说明，并按课程要求披露 AI 使用情况。"
)

document.add_heading("参考", level=1)
for ref in [
    "Fanaee-T, H. (2013). Bike Sharing. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894.",
    "Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. Progress in Artificial Intelligence. https://doi.org/10.1007/s13748-013-0040-3.",
    "Cameron, A. C., & Trivedi, P. K. (2013). Regression Analysis of Count Data (2nd ed.). Cambridge University Press.",
]:
    p = document.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    run = p.add_run(ref)
    set_run_font(run, size=9, color=GREY)

# 统一表格字体（表头已设置）
document.save(OUT)
print(f"已生成 {OUT}")
