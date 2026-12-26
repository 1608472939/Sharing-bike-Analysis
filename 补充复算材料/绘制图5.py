from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager

root=Path(__file__).resolve().parent
available = {font.name for font in fontManager.ttflist}
family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                           "PingFang SC", "SimHei", "WenQuanYi Zen Hei")
               if f in available), None)
if family is None:
    raise SystemExit("缺少中文字体。请安装微软雅黑、思源黑体或 Noto Sans CJK SC 后重试。")
regular = FontProperties(family=family, size=10)
bold = FontProperties(family=family, weight="bold", size=10)
with (root/'结果/图5_逻辑回归优势比.csv').open(encoding='utf-8-sig') as f:
    vals=np.array([float(r['优势比']) for r in csv.DictReader(f)]).reshape(3,3)
fig=plt.figure(figsize=(7.35,2.87),dpi=300,facecolor='white')
ax=fig.add_axes([.207,.172,.756,.666])
ax.set_xscale("log",base=2)
ax.set_xlim(.11,3.35)
ax.set_ylim(-.5,2.5)
ax.set_xticks([.125,.25,.5,1,2,3],['0.125','0.25','0.5','1','2','3'])
ax.set_yticks([2,1,0],['散客量高','注册用户量高','散客占比高'],fontproperties=bold,color='#204654')
ax.tick_params(axis='x',colors='#3B5963',length=0,pad=5,labelsize=9)
ax.tick_params(axis='y',length=0,pad=10)
ax.minorticks_off()
ax.spines[:].set_visible(False)
for y in [-.5,.5,1.5,2.5]:ax.axhline(y,color='#d7e3e4',lw=.8,clip_on=False)
for x in [.125,.25,.5,1,2,3]:ax.axvline(x,color='#56707b' if x==1 else '#e3eaeb',lw=1.05 if x==1 else .7,ls='--' if x==1 else '-',zorder=0)
for j,(c,marker,lab) in enumerate([('#527579','s','雾或多云'),('#0A6C90','o','雨雪'),('#BC511B','^','归一化气温升高 0.1')]):
    ax.scatter(vals[:,j],[2,1,0],s=50,marker=marker,c=c,zorder=4,edgecolors='white',linewidth=.65,label=lab)
    for i,x in enumerate(vals[:,j]):
        ax.annotate(f'{x:.3f}',xy=(x,2-i),xytext=(-4 if j==0 else 0,7 if j!=1 else -14),ha='center',textcoords='offset points',fontsize=9.4,fontweight='bold',color=c,bbox=dict(facecolor='white',edgecolor='none',pad=.45))
fig.text(.01,.916,'优势比（OR）',fontproperties=bold,color='#204654',va='center')
ax.legend(loc='center right',bbox_to_anchor=(1.02,1.185),ncol=3,frameon=False,handletextpad=.28,columnspacing=1.3,prop=regular,labelcolor='#204654',borderaxespad=0)
fig.savefig(root/'图5_逻辑回归优势比.png',dpi=320)
plt.close(fig)
