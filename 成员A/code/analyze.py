"""Rebuild member A's data, figures, report and offline prototype from UCI 275."""
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DATA = ROOT / "data"
TARGETS = ["casual", "registered"]
COUNTS = TARGETS + ["cnt"]
NAMES = ["散客", "注册用户"]
COLORS = ["#b55023", "#196c80"]
WEATHER = ["晴或少云", "雾或多云", "小雨／小雪等", "强降水等"]
HASH = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_table(table, name):
    table.to_csv(OUT / name, encoding="utf-8-sig", index=False)


def prepare():
    archive = DATA / "raw" / "uci275.zip"
    require(sha256(archive.read_bytes()).hexdigest() == HASH, "原始包校验失败")
    with ZipFile(archive) as z:
        h = pd.read_csv(z.open("hour.csv"), parse_dates=["dteday"])
        day = pd.read_csv(z.open("day.csv"), parse_dates=["dteday"])
    require(not h.isna().any().any(), "原始小时表含缺失值")
    require(h.instant.is_unique and not h.duplicated(["dteday", "hr"]).any(), "重复键")
    bounds = {"hr": (0,23), "mnth": (1,12), "weekday": (0,6), "season": (1,4),
              "weathersit": (1,4), "yr": (0,1), "holiday": (0,1), "workingday": (0,1)}
    for col, (lo, hi) in bounds.items():
        require(h[col].isin(range(lo, hi + 1)).all(), col)
    for col in ["temp", "atemp", "windspeed", "hum"]:
        require(h[col].between(0, 1).all(), col)
    for col in COUNTS:
        require(((h[col] >= 0) & (h[col] % 1 == 0)).all(), col)
    require((h.casual + h.registered == h.cnt).all(), "分项计数错误")
    d = h.dteday.dt
    require(((d.month == h.mnth) & (d.year == 2011 + h.yr) &
             ((d.dayofweek + 1) % 7 == h.weekday) &
             (h.workingday == ((d.dayofweek < 5) & (h.holiday == 0)))).all(), "日历编码错误")
    totals = h.groupby("dteday")[COUNTS].sum()
    pd.testing.assert_frame_equal(totals, day.set_index("dteday")[COUNTS].sort_index(), check_freq=False)
    h["timestamp"] = h.dteday + pd.to_timedelta(h.hr, unit="h")
    h = h.sort_values("timestamp").reset_index(drop=True)
    grid = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
    gaps = grid.difference(h.timestamp)
    save_table(gaps.to_frame(index=False, name="timestamp"), "缺失钟点.csv")
    h["humidity_zero"] = h.hum.eq(0).astype(int)
    h.to_csv(DATA / "hour_clean.csv", index=False, encoding="utf-8-sig")
    audit = {"小时观测数": len(h), "日表对账通过天数": len(day), "名义钟点数": len(grid),
             "缺失钟点数": len(gaps), "零湿度小时数": int(h.humidity_zero.sum()),
             "单元格缺失数": 0, "重复日期小时键数": 0}
    for col in COUNTS:
        q1, q3 = h[col].quantile([.25, .75])
        limit = q3 + 1.5 * (q3-q1)
        audit[col] = {"总计": int(h[col].sum()), "最大值": int(h[col].max()),
                      "箱线图上界": float(limit), "超过上界的小时数": int((h[col]>limit).sum())}
    (OUT / "质量核查.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return h, audit


def figures(h):
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ["Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC",
                             "WenQuanYi Zen Hei"] if f in available), None)
    require(font, "请安装思源黑体或微软雅黑后重新生成图表")
    plt.rcParams.update({"font.family": font, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.unicode_minus":False, "pdf.fonttype":42, "font.size":10})
    def finish(fig, file):
        fig.savefig(OUT / (file + ".png"), dpi=185, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    hourly = h.groupby(["workingday","hr"])[TARGETS].mean()
    for keys, name in [(["workingday","hr"],"按日型和钟点"),(["workingday"],"按日型"),(["weathersit"],"按天气")]:
        rows = []
        for k, g in h.groupby(keys):
            for col in TARGETS:
                s = g[col]
                rows.append(dict(zip(keys,k)) | {"user_type":col, "hours":len(s), "mean":s.mean(),
                            "p25":s.quantile(.25), "median":s.median(), "p75":s.quantile(.75), "total":s.sum()})
        save_table(pd.DataFrame(rows), name+".csv")
    fig, axes = plt.subplots(1,2,figsize=(9,3.1),sharey=True,layout="constrained")
    for ax, daytype, title in zip(axes,[1,0],["工作日","非工作日"]):
        for col, label, color in zip(TARGETS,NAMES,COLORS):
            ax.plot(hourly.loc[daytype,col], color=color,label=label,marker="o",ms=2.7)
        ax.set(title=title, xlabel="当地钟点", xticks=[0,4,8,12,16,20,23])
        ax.grid(axis="y",alpha=.19)
    axes[0].set_ylabel("平均租赁量（次／小时）")
    axes[1].legend(frameon=False)
    finish(fig,"01_小时曲线")

    for group, labels, filename in [("workingday",["非工作日","工作日"],"02_日型分布"),
                                    ("weathersit",WEATHER,"03_天气分布")]:
        fig,axes = plt.subplots(1,2,figsize=(9,3.1),sharey=True,layout="constrained")
        groups = list(h.groupby(group))
        for ax,col,title,color in zip(axes,TARGETS,NAMES,COLORS):
            vals = [g[col] for _,g in groups]
            ax.boxplot(vals,patch_artist=True,boxprops={"facecolor":color,"alpha":.42},
                       medianprops={"color":"#172d36"},showfliers=False)
            ax.scatter(range(1,len(vals)+1),[v.mean() for v in vals],marker="D",s=20,color=color,label="均值")
            ax.set_xticks(range(1,len(vals)+1),[f"{l}\n{len(v):,} h" for l,v in zip(labels,vals)],fontsize=8)
            ax.set_title(title)
            ax.grid(axis="y",alpha=.19)
        axes[0].set_ylabel("租赁量（次／小时）")
        axes[1].legend(frameon=False)
        finish(fig,filename)
    cols = ["temp","atemp","hum","windspeed","casual","registered"]
    corr = h[cols].corr()
    save_table(corr.rename_axis("variable").reset_index(),"相关矩阵.csv")
    fig,ax=plt.subplots(figsize=(7.4,3.0),layout="constrained")
    sub=corr.loc[cols[:4],TARGETS].T
    im=ax.imshow(sub,aspect="auto",vmin=-1,vmax=1,cmap="RdBu",alpha=.83)
    ax.set_xticks(range(4),["气温","体感温度","湿度","风速"])
    ax.set_yticks([0,1],NAMES)
    for (i,j),v in np.ndenumerate(sub.to_numpy()):
        ax.text(j,i,f"{v:+.2f}",ha="center",va="center")
    fig.colorbar(im,ax=ax,label="Pearson r")
    finish(fig,"04_气象相关")


def publish(h, audit):
    sections = [
        ("数据处理与质量核查", None, [
         "研究对象为华盛顿特区 Capital Bikeshare 2011—2012 年的小时租赁次数。同一人可多次租赁。按用户类型比较日内节律、工作日差异及天气关联，为高峰调度与散客推广提供依据。",
         f"原始小时表含 {len(h):,} 行，覆盖 731 天。散客共 620,017 次，注册用户共 2,672,662 次。逐小时验证两类之和等于总量，再对三项计数分别按日求和，与 day.csv 全部吻合。",
         "解析日期，生成当地日期与钟点组成的 timestamp，按时间升序排列。原始字段均无空值，记录编号和日期–钟点键均唯一。计数、气象取值、类别范围及工作日历编码均通过检查。",
         "按每天 24 个名义钟点展开，17,544 个位置中有 165 个未记录。当地夏令时可能影响钟点解释。保留原始观测，不将空档填为零；所有小时均值以实际观测小时为分母。",
         f"2011-03-10 有 {audit['零湿度小时数']} 小时湿度为零，保留并标注 humidity_zero，便于建模时剔除该日做敏感性检验。总量单小时最高 977 次，超过全样本箱线图上界的有 {audit['cnt']['超过上界的小时数']} 小时。计数通过对账，保留高峰。",
         "季节编码在 UCI 网页与原包说明中的命名不一致，保留 1–4 原码。气温、体感温度和风速沿用归一化值。工作日指非节假日的周一至周五。时间与天气编码由模型作为类别处理。"]),
        ("工作日的注册用户呈现早晚双峰", "01_小时曲线", [
         "工作日 8 时与 17 时，注册用户平均每小时租赁 454.7 和 468.4 次。非工作日同一时点分别为 85.2 和 211.7 次。该节律与通勤解释一致，数据本身未记录出行目的。",
         "散客在非工作日 14 时达到峰值，平均 139.6 次／小时，工作日同一钟点为 45.9 次。可优先在非工作日午后试行散客推广，再用实际转化数据验证。"]),
        ("非工作日散客更多，工作日注册用户更多", "02_日型分布", [
         "散客在非工作日和工作日的小时均值分别为 57.4 与 25.6 次，中位数分别为 24 与 14 次。注册用户在这两类日子的均值分别为 124.0 与 167.6 次，中位数分别为 93 与 127 次。均值和中位数的差异方向一致。",
         "图中箱体为第 25 至 75 百分位，中线为中位数，菱形为均值。须线延伸至距箱体不超过 1.5 倍四分位距的最远观测。为便于读图省略须外散点，统计量使用全部小时。"]),
        ("小雨雪类天气下，散客均值的相对降幅更大", "03_天气分布", [
         "天气 1 类至 3 类，散客均值从 40.5 降至 16.1 次／小时，低 60.4%；注册用户从 164.3 降至 95.5 次／小时，低 41.9%。按绝对量比较，注册用户的差距更大。图中各组样本量为小时数。",
         "第 4 类仅有 3 小时，以原码保留，不据此推断极端天气效应。不同天气下的季节和钟点构成可能不同，相对差距须由成员 B 控制这些因素后检验。箱线图口径同日型分布。"]),
        ("散客租赁量与气温的正相关更强", "04_气象相关", [
         "按全部观测小时计算，气温与散客、注册用户租赁量的 Pearson 相关系数分别为 0.460、0.335；湿度对应 −0.347、−0.274。这些是未调整的同期相关，不能解释为气温变化导致的需求增量。",
         "气温与体感温度的相关系数为 0.988。交接建模时可先选气温，另以体感温度替换检验稳健性。比较天气敏感性应考察同一量纲的效应及其不确定性。"])]
    panels = []
    with PdfPages(OUT/"成员A_数据处理与探索分析.pdf") as pdf:
        for idx,(title,file,notes) in enumerate(sections):
            fig=plt.figure(figsize=(8.27,8.4 if file else 10.0))
            fig.text(.08,.94,"共享单车用户类型差异研究   /   数据与探索分析",fontsize=10,color=COLORS[1])
            fig.text(.08,.875,title,fontsize=18,weight="bold")
            img_html=""
            y=.80
            if file:
                path=OUT/(file+".png")
                ax=fig.add_axes([.065,.45,.87,.35])
                ax.imshow(plt.imread(path)); ax.axis("off")
                y=.41
                img_html=f'<img alt="{title}" src="data:image/png;base64,{b64encode(path.read_bytes()).decode()}">'
            for note in notes:
                lines=textwrap.wrap(note, 38,break_long_words=True)
                fig.text(.08,y,"\n".join(lines),va="top",fontsize=11,linespacing=1.5)
                y-=len(lines)*(.029 if file else .024)+.035
            fig.text(.08,.045,"资料来源  Fanaee-T (2013), UCI Bike Sharing   ·   DOI 10.24432/C5W894",fontsize=8)
            fig.text(.90,.045,str(idx+1),fontsize=9)
            pdf.savefig(fig); plt.close(fig)
            panels.append(f'<section id="s{idx}"><h2>{title}</h2>{img_html}'+''.join(f'<p>{n}</p>' for n in notes)+'</section>')
    buttons=''.join(f'<button onclick="show({i})">{label}</button>' for i,label in enumerate(["质量核查","小时曲线","工作日分布","天气分布","气象相关"]))
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>共享单车 · 用户类型比较</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f6f8f7;color:#20363b;font:16px/1.75 "Microsoft YaHei",sans-serif}main{max-width:980px;margin:auto;padding:24px}h1{font-size:clamp(23px,4vw,38px);margin:0}h2{font-size:clamp(18px,3vw,25px)}nav{display:flex;gap:6px;flex-wrap:wrap;margin:20px 0}button{background:white;border:1px solid #bdcccd;padding:8px 12px;border-radius:5px;cursor:pointer;color:#193e44}button.active{background:#145b66;color:white}section{padding:12px 24px;background:white;border:1px solid #d4dfdc;border-radius:6px}img{width:100%}footer{margin-top:16px;font-size:13px}a{color:#196c80}</style><main>
    <h1>共享单车的两类用户</h1><div>华盛顿特区 · 2011–2012 · 每条观测代表一小时</div><nav>'''
    html+=buttons+"</nav>"+"".join(panels)+'''<footer>Fanaee-T (2013) · <a href="https://doi.org/10.24432/C5W894">UCI Bike Sharing</a> · CC BY 4.0</footer></main>
    <script>function show(i){document.querySelectorAll('section').forEach((s,j)=>s.hidden=i!==j);document.querySelectorAll('button').forEach((b,j)=>{b.classList.toggle('active',i===j);b.setAttribute('aria-pressed',i===j)})}show(0)</script></html>'''
    (OUT/"探索分析.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    hourly, audit = prepare()
    figures(hourly)
    publish(hourly,audit)
    print(f"已核对 {len(hourly):,} 行，结果位于 {OUT}")
