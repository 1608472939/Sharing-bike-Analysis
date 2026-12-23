"""表 12。以测试期散客量和占比同时达标为同一真值，比较三种筛选规则。"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def compare(repo):
    out = repo / "成员C/results"
    pred = pd.read_csv(out / "测试预测.csv", parse_dates=["timestamp"])
    metrics = pd.read_csv(out / "评估.csv")
    chosen = metrics[metrics.样本 == "测试"].set_index("目标")
    if not chosen.index.is_unique:
        raise ValueError("每个目标应当只有一行测试结果。")
    actual = pd.read_csv(repo / "成员A/data/hour_clean.csv", parse_dates=["timestamp"])
    train = actual[actual.timestamp < "2012-07-01"]
    test = actual[actual.timestamp.between("2012-10-01", "2013-01-01", inclusive="left")]
    if (len(train) != 13003 or len(test) != 2168 or not pred.timestamp.is_unique
            or not pred.timestamp.equals(test.timestamp.reset_index(drop=True))):
        raise ValueError("测试预测和清洗表时间戳不一致，请先重新运行 train.py。")
    selected, labels = {}, {}
    for key, train_values, test_values in [
        ("散客", train.casual, test.casual),
        ("散客占比", train.casual / train.cnt, test.casual / test.cnt),
    ]:
        cut = train_values.quantile(0.75)
        prob, threshold = pred[key + "概率"], chosen.at[key, "阈值"]
        if (not np.isclose(cut, chosen.at[key, "界值"], rtol=1e-12, atol=0)
                or not prob.between(0, 1).all() or not 0 < threshold < 1):
            raise ValueError(f"{key}的界值、阈值或概率不合法。")
        labels[key] = test_values.ge(cut).reset_index(drop=True)
        np.testing.assert_array_equal(labels[key], pred[key + "实际"], err_msg=f"{key}标签不一致")
        selected[key] = prob.ge(threshold)
        np.testing.assert_array_equal(
            [(selected[key] & labels[key]).sum(), (selected[key] & ~labels[key]).sum()],
            chosen.loc[key, ["TP", "FP"]].to_numpy(), err_msg=f"{key}与评估表不一致")

    y = labels["散客"] & labels["散客占比"]
    a, b = selected["散客"], selected["散客占比"]
    rows = []
    for name, mask in [("全部小时", pred.index >= 0), ("只看散客量", a),
                       ("只看散客占比", b), ("同时满足", a & b)]:
        tp = int((mask & y).sum())
        n, positives = int(mask.sum()), int(y.sum())
        if not n or not positives:
            raise ValueError(f"{name}没有入选小时或实际达标小时，无法计算精确率和召回率。")
        rows.append([name, n, tp, n - tp, positives - tp, tp / n, tp / positives])
    result = pd.DataFrame(rows, columns=["规则", "入选", "命中", "误报", "漏报", "精确率", "召回率"])
    joint = pd.read_csv(out / "联合筛选.csv")
    np.testing.assert_array_equal(result.iloc[-1, 1:5].to_numpy(),
                                  joint.loc[0, ["选中", "TP", "FP", "FN"]].to_numpy(),
                                  err_msg="请核对联合筛选与测试预测的版本。")
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    comparison = compare(root)
    comparison.to_csv(root / "成员C/results/筛选对照.csv", index=False,
                      encoding="utf-8-sig", lineterminator="\n")
    print(comparison.to_string(index=False))
