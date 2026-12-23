"""总报告表 9 的独立复核。直接用 A 的清洗表、B 的 M2 参数和预测，不重新选模。"""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


TERMS = {"C(weather3)[T.3]": "雨雪相对晴或少云", "temp10": "归一化气温增加0.1"}


def design_matrix(d):
    columns = {"Intercept": np.ones(len(d)), "temp10": 10 * d.temp,
               "hum10": 10 * d.hum, "wind10": 10 * d.windspeed}
    for key in ["yr", "workingday", "holiday", "humidity_zero"]:
        columns[key] = d[key]
    for key, series in [("mnth", d.mnth), ("hr", d.hr), ("weather3", d.weathersit.clip(upper=3))]:
        for value in sorted(series.unique())[1:]:
            name = f"C({key})[T.{value}]"
            columns[name] = series.eq(value).astype(float)
            if key == "hr":
                columns["workingday:" + name] = columns[name] * d.workingday
    return pd.DataFrame(columns)


def hac(impact, lag):
    # 按观测顺序取滞后，Bartlett 权重，无小样本修正。
    var = np.sum(impact**2, axis=0)
    for j in range(1, lag + 1):
        var += 2 * (1 - j / (lag + 1)) * np.sum(impact[j:] * impact[:-j], axis=0)
    if not np.all(np.isfinite(var) & (var > 0)):
        raise ValueError("系数的 HAC 方差无效。")
    return np.sqrt(var)


def compare(repo):
    b = repo / "成员B/results"
    meta = json.loads((b / "模型参数.json").read_text(encoding="utf-8"))
    data = pd.read_csv(repo / "成员A/data/hour_clean.csv", parse_dates=["timestamp"])
    pred = pd.read_csv(b / "全样本预测.csv", parse_dates=["timestamp"])
    if (meta["selected_model"] != {"casual": "M2", "registered": "M2"}
            or not data.timestamp.is_unique or not data.timestamp.is_monotonic_increasing
            or not data.timestamp.equals(pred.timestamp)):
        raise ValueError("请核对 M2 模型和 A、B 的逐小时时间戳。")
    fit = data.timestamp < "2012-10-01"
    if fit.sum() != 15211 or not fit.equals(pred.split.isin(["训练", "验证"])):
        raise ValueError("拟合样本与 B 的训练、验证划分不一致。")
    d = data[fit]
    design = design_matrix(d)
    groups = []
    for target in ("casual", "registered"):
        model = meta["models"][target]
        c = pd.DataFrame(model["coefficients"]).set_index("term")
        x = design[c.index].to_numpy(float)
        mu = np.exp(x @ c.beta.to_numpy())
        y = d[target].to_numpy()
        msg = f"{target} 的拟合数据与 B 的输出不符，请用同一份清洗表重新训练。"
        np.testing.assert_array_equal(y, pred.loc[fit, "actual_" + target], err_msg=msg)
        np.testing.assert_allclose(mu, pred.loc[fit, "pred_" + target], rtol=1e-9, err_msg=msg)
        # 固定 NB2 的离散参数，用观测信息矩阵的逆乘逐小时得分。
        alpha = model["alpha"]
        score = x * ((y - mu) / (1 + alpha * mu))[:, None]
        weight = mu * (1 + alpha * y) / (1 + alpha * mu)**2
        info = x.T @ (weight[:, None] * x)
        impact = np.linalg.solve(info, score.T).T[:, c.index.get_indexer(list(TERMS))]
        coeff = c.loc[list(TERMS)]
        np.testing.assert_allclose(hac(impact, 24), coeff.se_hac, rtol=1e-5)
        groups.append((coeff.beta.to_numpy(), impact))

    delta = groups[0][0] - groups[1][0]
    paired = groups[0][1] - groups[1][1]
    rows = []
    for lag in (24, 168):
        # 双侧 Wald 检验；先对齐两组的逐时影响函数，再估计系数差的长期方差。
        for label, db, se in zip(TERMS.values(), delta, hac(paired, lag)):
            rows.append(dict(变量=label, 滞后阶数=lag, 系数差=db, 标准误=se,
                             IRR比=np.exp(db), 下限=np.exp(db - 1.959964 * se),
                             上限=np.exp(db + 1.959964 * se),
                             双侧P=math.erfc(abs(db / se) / math.sqrt(2))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    result = compare(root)
    result.to_csv(root / "成员C/results/组间对比.csv", index=False,
                  encoding="utf-8-sig", lineterminator="\n")
    print(result.to_string(index=False))
