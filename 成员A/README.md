# 成员 A ｜共享单车数据处理与探索分析

双击 **results/探索分析.html** 可离线查看数据质量、两种用户的小时曲线、工作日与天气分布，以及连续气象变量的相关性。**results/成员A_数据处理与探索分析.pdf** 是可并入小组报告的数据分析分册。四幅同名 PNG 可插入答辩 PPT。

## 数据与代码

使用 Python 进行日期编码、分组统计和制图，方便 B 用同一套特征拟合计数回归，C 用同一语言接入分类原型。已用 pandas 3.0.1、NumPy 2.3.5、Matplotlib 3.11.2 运行。重新生成时需要支持这些版本的 Python（如 3.12）及中文字体（微软雅黑或思源黑体等）。在本目录执行以下命令。

```shell
python -m pip install pandas==3.0.1 numpy==2.3.5 matplotlib==3.11.2
python code/analyze.py
```

- `data/raw/uci275.zip` 保存官方发布的 hour.csv、day.csv 和 Readme.txt。脚本校验 SHA-256 后直接读取。日表只用于核对同一天的三项计数。
- `data/hour_clean.csv` 每行代表一个实际观测小时，含原始 17 列以及 timestamp 和 humidity_zero。保留所有 17,379 行、原始量纲和原始类别编码。CSV 使用 UTF-8 BOM。
- `results/缺失钟点.csv` 列出名义时间网格中缺少的日期与小时，`质量核查.json` 记录核查数和箱线图界限。按天气、日型、日型和钟点的 CSV 均提供组内小时数、均值、中位数、四分位数和总和；hours 在两类用户行中重复，计算观测小时数时只取其中一类。

## 建模交接

| 字段 | 含义与用法 |
|---|---|
| casual、registered、cnt | 散客、注册用户、总租赁次数。B 分别用前两列作响应。三列之间存在确定的加法关系，拟合或预测时应从特征中排除三列。C 若根据散客占比定义分类标签，同样排除当小时占比及其组成项。 |
| dteday、hr、timestamp、instant | 日期、钟点 0–23、派生的当地日期时间、原始行编号。钟点可作为类别刻画双峰。按时间切分时用 timestamp 排序，instant 仅供追溯。 |
| yr、mnth、season | yr 为 0/1，对应 2011/2012；月份为 1–12。季节保留编号 1–4，避免原始说明与网页季节命名冲突。月份和季节信息重叠，可分开试验。 |
| workingday、weekday、holiday | 工作日为 1，其余为 0；星期从周日 0 到周六 6；节假日为 1。这些字段有结构性联系，建模时检查设计矩阵。 |
| weathersit | 1 晴或少云，2 雾或多云，3 小雨或小雪等，4 强降水等。作为类别使用。若合并 3/4 类，记录理由并对照保留原码的结果。 |
| temp、atemp、hum、windspeed | 均为归一化数值。hum 乘 100 对应相对湿度百分数。temp 与 atemp 高度相关，建议用其中一个作为基准。 |
| humidity_zero | 当 hum 等于零时记 1。用于对照保留／排除可疑湿度记录的模型结果。 |

C 的 Streamlit 主程序若与 `eda_panel.py` 同在 code 目录，可在可视化标签页中调用以下入口，保留 results 与 code 的相对位置。已有页面内嵌全部图像，独立展示无需安装 Streamlit。

```python
from eda_panel import render_eda
render_eda()
```

## 答辩讲述（约一分钟）

我们把每个实际记录的小时作为一个观测，先核对散客与注册用户之和，再用独立发布的日表核对每日合计。请看小时曲线：工作日早 8 时与晚 5 时，注册用户分别达到每小时约 455 和 468 次。换到非工作日，散客的高峰则在下午 2 时。天气图中，从晴或少云到小雨雪类，散客小时均值低约六成，注册用户低约四成。前一张图给出可能的调度时段，后一张图提出需要检验的问题：控制季节、钟点与年度差异后，两类用户的天气敏感性是否依然不同？

## 来源与过程记录

Fanaee-T, H. (2013). Bike Sharing. UCI Machine Learning Repository. 数据依 CC BY 4.0 共享。本项目增加两列、质量核查、汇总及图表。[数据集与许可](https://doi.org/10.24432/C5W894) · [许可条款](https://creativecommons.org/licenses/by/4.0/)

原包指定引用的论文为 Fanaee-T 与 Gama 的 *Event labeling combining ensemble detectors and background knowledge*。[论文 DOI](https://doi.org/10.1007/s13748-013-0040-3)

成员 A 的交接依据为清洗表、731 天对账结果、四幅数据图及各组统计明细。AI 辅助完成了代码编写、运行核查、图表与报告初稿。全文展示的是未经调整的描述统计；小组可在 B/C 的模型完成后补入系数、区间与预测评估。
