"""表 10。按日期类型、左闭右开时段和天气统计租赁次数，不推算站点库存。"""
from pathlib import Path
import sys

import pandas as pd


PERIODS = [
    ("工作日", 1, 7, 10), ("工作日", 1, 10, 16),
    ("工作日", 1, 16, 19), ("工作日", 1, 19, 21),
    ("非工作日", 0, 11, 18), ("每日", None, 0, 6),
]
WEATHER = {1: "晴或少云", 2: "雾或多云", 3: "雨雪"}


def summarize(data):
    stamp = pd.to_datetime(data.timestamp)
    if not (len(data) == 17379 and stamp.is_unique and
            stamp.eq(pd.to_datetime(data.dteday) + pd.to_timedelta(data.hr, unit="h")).all()
            and data.hr.isin(range(24)).all() and data.workingday.isin([0, 1]).all()
            and data.weathersit.isin([1, 2, 3, 4]).all() and data.cnt.gt(0).all()
            and data[["casual", "registered"]].ge(0).all().all()
            and (data.casual + data.registered).eq(data.cnt).all()):
        raise ValueError("请核对成员 A 的清洗表、日期钟点、天气编码和两组租赁量。")
    data = data.assign(天气=data.weathersit.clip(upper=3).map(WEATHER))
    q4 = data[(stamp >= "2012-10-01") & (stamp < "2013-01-01")]
    if len(q4) != 2168:
        raise ValueError("测试期小时数不符。")
    rows = []
    for sample, frame in [("全样本", data), ("2012年第四季度", q4)]:
        for label, work, start, end in PERIODS:
            mask = frame.hr.between(start, end, inclusive="left")
            if work is not None:
                mask &= frame.workingday.eq(work)
            section = frame[mask]
            period = f"{start:02d}:00–{end:02d}:00"
            for weather in [*WEATHER.values(), "全部"]:
                part = section if weather == "全部" else section[section.天气 == weather]
                if part.empty:
                    raise ValueError(f"缺少记录：{sample} {label} {period} {weather}")
                total = part.cnt.sum()
                rows.append([sample, label, period, weather, len(part), total,
                             part.casual.mean(), part.registered.mean(), part.cnt.mean(),
                             part.registered.sum() / total, part.casual.sum() / total])
    return pd.DataFrame(rows, columns=[
        "样本期", "日期类型", "时段", "天气", "观测小时数", "总租赁次数",
        "散客小时均值", "注册用户小时均值", "总量小时均值", "注册租赁占比", "散客租赁占比",
    ])


if __name__ == "__main__":
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    result = summarize(pd.read_csv(repo / "成员A/data/hour_clean.csv"))
    result.to_csv(repo / "成员C/results/分时调度统计.csv", index=False,
                  encoding="utf-8-sig", lineterminator="\n")
    print(result.loc[result.样本期.eq("全样本"),
                     ["日期类型", "时段", "天气", "观测小时数", "总量小时均值"]].round(1).to_string(index=False))
