# 成员 C ｜共享单车需求实验室

在完整项目目录中双击 **[单车需求.html](单车需求.html)** 即可离线使用，无需安装 Python 或启动服务。保留成员 A、B、C 三个目录的相对位置。预测、评估和校准图已内嵌，探索图片、完整分析和下载文件使用相对路径。

[分类报告与演示讲稿](分类报告与演示讲稿.md) · [联调记录](联调记录.md) · [项目仓库](https://github.com/1608472939/Sharing-bike-Analysis) · [Issue #4](https://github.com/1608472939/Sharing-bike-Analysis/issues/4)

## 四个页面

| 页面 | 建议操作 | 读数口径 |
|---|---|---|
| 情景预测 | 选择预设，点击曲线或拖动钟点，再切换天气 | B 估计期望次数，C 估计超过训练期门槛的概率 |
| 数据探索 | 切换四图或查看 A 的完整探索分析 | 17,379 个记录小时的原始分布 |
| 次数回归 | 比较 M0–M2 并展开嵌套检验和系数表 | 训练诊断、验证表现、测试误差及 HAC 区间 |
| 分类评估 | 展开验证结果，切换校准目标，查看联合规则 | 测试期 2,168 小时，点击下载可获取明细 |

## 复现与验证

使用 Python 3.10+、NumPy、pandas，测试脚本使用 Node.js 18+。在成员 C 目录运行以下命令。

```sh
python -m pip install numpy pandas
python -B code/train.py
node code/check.cjs
```

`train.py` 重新拟合三套逻辑回归并比较基础与扩展特征。`dashboard.py` 使用训练期确定的标签及验证期选出的模型、阈值，在测试期计算校准和推广指标，读取 A 的清洗表与 B 的结果，生成 HTML。每次修改模板、样式、脚本或任一模型后都要重新生成。B 参数和关联结果由 [B 的训练流程](../成员B/README.md) 提供，C 不重新估计负二项回归。

- A 提供 `data/hour_clean.csv`、探索网页及四图。小时缺口不补零，零湿度保留标记，天气 3 和 4 合并。
- B 提供 `results/模型参数.json`、全样本预测及拟合与诊断表。构建时按时间戳和目标次数核对 A/B 记录。网页从系数直接计算，按 UCI 归一化气象值乘 10 进入模型。
- C 生成 `results/评估.csv`、`系数.csv`、`测试预测.csv`、`概率校准.csv`、`校准分箱.csv` 和 `联合筛选.csv`。标签来源仅用于训练与评估，模拟时不输入租赁次数。

可选的浏览器自动化检查需要 Playwright 和 Edge。可在独立环境中安装 Playwright，确保 Node 能解析该模块后执行 `node code/browser-check.cjs`。也可传入解压后的 HTML 路径和截图目录作为两个参数。浏览器检查与日常演示相互独立。

数据来自 Fanaee-T (2013) [UCI Bike Sharing](https://doi.org/10.24432/C5W894)，依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可共享。AI 辅助代码实现、统计核查、网页测试与讲稿起草。
