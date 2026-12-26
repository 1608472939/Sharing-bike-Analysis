"""复算图 5、表 12 至表 14 和注册用户预警阈值对照。Python 3.10+，只用标准库。"""
from pathlib import Path
from statistics import quantiles
from math import exp, isclose, isfinite
import csv
import sys

home = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else home.parent
source = repo / "成员C" / "results"
out = home / "结果"
out.mkdir(exist_ok=True)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, header, records):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(records)
    print(name, len(records), "行")


def check(test, message):
    if not test:
        raise ValueError(message)


def summarize(selected, truth):
    hits = len(selected & truth)
    check(selected and truth, "入选或实际达标时段为空")
    return [len(selected), hits, len(selected - truth), len(truth - selected),
            hits / len(selected), hits / len(truth)]


def main():
    data = read(repo / "成员A/data/hour_clean.csv")
    train = [r for r in data if r["timestamp"] < "2012-07-01"]
    test = [r for r in data if "2012-10-01" <= r["timestamp"] < "2013-01-01"]
    pred = read(source / "测试预测.csv")
    met = [r for r in read(source / "评估.csv") if r["样本"] == "测试"]
    models = {r["目标"]: r for r in met}
    check(len(train) == 13003 and len(test) == len(pred) == 2168, "样本量不符")
    check(len({r["timestamp"] for r in data}) == len(data) == 17379, "请核对逐小时清洗表")
    check([r["timestamp"] for r in pred] == [r["timestamp"] for r in test], "时间戳未对齐")
    check(len(met) == len(models) == 3, "测试集各目标应各有一套模型")
    keys = ["散客", "注册", "散客占比"]
    variables = [lambda r: int(r["casual"]), lambda r: int(r["registered"]),
                 lambda r: int(r["casual"]) / int(r["cnt"])]
    truth, chosen, scores = {}, {}, {}
    for k, get_value in zip(keys, variables):
        cut = quantiles([get_value(r) for r in train], n=4, method="inclusive")[2]
        check(isclose(cut, float(models[k]["界值"]), rel_tol=1e-12), k + "界值不符")
        truth[k] = {i for i, r in enumerate(test) if get_value(r) >= cut}
        check(truth[k] == {i for i, r in enumerate(pred) if int(r[k + "实际"])}, k + "标签不符")
        scores[k] = [float(r[k + "概率"]) for r in pred]
        threshold = float(models[k]["阈值"])
        check(0 < threshold < 1 and all(0 <= val <= 1 for val in scores[k]), k + "概率或阈值无效")
        chosen[k] = {i for i, val in enumerate(scores[k]) if val >= threshold}
        check(summarize(chosen[k], truth[k])[1:4] == [int(models[k][j]) for j in ("TP", "FP", "FN")],
              k + "分类指标与测试预测不符")

    # 系数以数据文件中的实际特征为准。temp 对应原归一化值乘以 10。
    beta = {r[""]: r for r in read(source / "系数.csv")}
    factors = [("mist", "雾或多云相对晴或少云"), ("rain", "雨雪相对晴或少云"), ("temp", "归一化气温升高0.1")]
    odds = []
    for k in keys:
        for var, label in factors:
            b = float(beta[var][k])
            check(isfinite(b), "系数不是有限值")
            odds.append([k, models[k]["模型"], label, b, exp(b)])
    headings = ["入选", "命中", "误报", "漏报", "精确率", "召回率"]
    alerts = []
    for threshold in (0.1, float(models["注册"]["阈值"])):
        sel = {i for i, x in enumerate(scores["注册"]) if x >= threshold}
        alerts.append([threshold, *summarize(sel, truth["注册"])])

    y = truth["散客"] & truth["散客占比"]
    joint = chosen["散客"] & chosen["散客占比"]
    original = [[k, *summarize(s, y)] for k, s in [
        ("只看散客量", chosen["散客"]), ("只看散客占比", chosen["散客占比"]), ("同时满足", joint)]]
    check([row[1:5] for row in original] == [[int(r[h]) for h in headings[:4]]
          for r in read(source / "筛选对照.csv") if r["规则"] != "全部小时"], "表 12 复算不一致")
    # K 沿用原联合规则的入选数。只用预测概率决定排名，不利用真实标签调节阈值。
    count = len(joint)
    check(0 < count < len(pred), "无法确定固定名额")
    limited = [["联合筛选", *summarize(joint, y), count, len(y & joint)]]
    for k in ("散客", "散客占比"):
        order = sorted(range(len(pred)), key=lambda i: (-scores[k][i], pred[i]["timestamp"]))
        check(scores[k][order[count-1]] > scores[k][order[count]], "名额边界有并列，请核对")
        sel = set(order[:count])
        limited.append([k + "达标概率排序", *summarize(sel, y), len(joint & sel), len(joint & sel & y)])
    monthly = []
    for month in sorted({r["timestamp"][:7] for r in test}):
        scope = {i for i, r in enumerate(test) if r["timestamp"].startswith(month)}
        n = len(y & scope)
        monthly.append([month, len(scope), n, n/len(scope), *summarize(joint & scope, y & scope)])
    check([sum(r[i] for r in monthly) for i in (1, 2, 4, 5, 6, 7)] ==
          [len(test), len(y), *original[-1][1:5]], "分月合计不符")
    write("图5_逻辑回归优势比", ["目标", "模型", "比较条件", "系数", "优势比"], odds)
    write("注册用户预警对照", ["阈值", *headings], alerts)
    write("表12_原规则", ["筛选规则", *headings], original)
    write("表13_相同名额", ["筛选规则", *headings, "与联合规则共同入选", "共同命中"], limited)
    write("表14_分月表现", ["月份", "观测小时", "实际达标", "实际达标率", *headings], monthly)


if __name__ == "__main__":
    main()
