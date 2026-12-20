"""成员B：共享单车小时租赁量的计数回归（Poisson / 负二项）。

运行：
    python code/train_regression.py
    python code/train_regression.py --data ../成员A/data/hour_clean.csv

输出写入 成员B/results/。默认优先读取成员A清洗后的 hour_clean.csv；
若找不到，则读取原始 hour.csv 并按同一口径生成 timestamp 与 humidity_zero。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import warnings
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from matplotlib import font_manager, ticker
from scipy import stats
from scipy.optimize import minimize_scalar

# ----------------------------- 基本设定 -----------------------------
TARGETS = ["casual", "registered"]
TARGET_NAMES = {"casual": "散客", "registered": "注册用户"}
COLORS = {"casual": "#b55023", "registered": "#196c80"}
TRAIN = (pd.Timestamp("2011-01-01"), pd.Timestamp("2012-06-30"))
VALID = (pd.Timestamp("2012-07-01"), pd.Timestamp("2012-09-30"))
TEST = (pd.Timestamp("2012-10-01"), pd.Timestamp("2012-12-31"))
SENS_DROP_ZERO = 22
RNG = np.random.default_rng(2026)

# 基准：晴/少云=1，雾/多云=2，雨雪=3；月份基准=1月，钟点基准=0时。
BASE = (
    "yr + C(mnth) + workingday + holiday + C(weather3) + "
    "temp10 + hum10 + wind10 + humidity_zero"
)
FORMULAS = {
    "M0": BASE,
    "M1": BASE + " + C(hr)",
    "M2": BASE + " + C(hr) + workingday:C(hr)",
}
FORMULA_NAMES = {
    "M0": "日历—气象主效应（不含钟点）",
    "M1": "M0 + 钟点固定效应",
    "M2": "M1 + 工作日×钟点交互",
}
SELECTED = {"casual": "M2", "registered": "M2"}
FINAL_FORMULA = FORMULAS["M2"]
SENS_FORMULA = FINAL_FORMULA.replace(" + humidity_zero", "")


# ----------------------------- 工具函数 -----------------------------
def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def resolve_data(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = ROOT / path
        require(path.exists(), f"找不到数据文件：{path}")
        return path

    candidates = [
        ROOT.parent / "成员A" / "data" / "hour_clean.csv",
        ROOT / "data" / "hour_clean.csv",
        ROOT.parent / "bike+sharing+dataset" / "hour.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "未找到 hour_clean.csv 或 hour.csv。请用 --data 指定数据路径。"
    )


def load_hourly(path: Path) -> pd.DataFrame:
    """读取成员A清洗表；若为原始表，则补齐同样的派生字段。"""
    d = pd.read_csv(path, encoding="utf-8-sig")
    require("hr" in d.columns, "输入必须为小时表 hour.csv / hour_clean.csv")
    d["dteday"] = pd.to_datetime(d["dteday"])
    if "timestamp" not in d.columns:
        d["timestamp"] = d["dteday"] + pd.to_timedelta(d["hr"], unit="h")
    else:
        d["timestamp"] = pd.to_datetime(d["timestamp"])
    if "humidity_zero" not in d.columns:
        d["humidity_zero"] = d["hum"].eq(0).astype(int)

    require(len(d) == 17_379, f"小时表应有 17,379 行，实际 {len(d):,} 行")
    require(not d.isna().any().any(), "小时表含缺失值")
    require(not d.duplicated(["dteday", "hr"]).any(), "日期—小时键重复")
    require((d["casual"] + d["registered"] == d["cnt"]).all(), "分项计数之和不等于 cnt")
    require(((d[["casual", "registered", "cnt"]] >= 0).all()).all(), "计数出现负值")
    require(d["weathersit"].between(1, 4).all(), "weathersit 超出 1–4")
    require(d["workingday"].isin([0, 1]).all(), "workingday 非 0/1")
    require(d["holiday"].isin([0, 1]).all(), "holiday 非 0/1")

    d = d.sort_values("timestamp").reset_index(drop=True)
    d["weather3"] = np.where(d["weathersit"] >= 3, 3, d["weathersit"]).astype(int)
    d["temp10"] = d["temp"] * 10
    d["hum10"] = d["hum"] * 10
    d["wind10"] = d["windspeed"] * 10

    d["train"] = d["dteday"].between(*TRAIN)
    d["valid"] = d["dteday"].between(*VALID)
    d["test"] = d["dteday"].between(*TEST)
    d["split"] = np.select(
        [d["train"], d["valid"], d["test"]], ["训练", "验证", "测试"], "其他"
    )
    require((d["split"] != "其他").all(), "日期超出预期范围")
    require(
        (int(d["train"].sum()), int(d["valid"].sum()), int(d["test"].sum()))
        == (13_003, 2_208, 2_168),
        "时间切分的样本数不符合与成员C一致的约定",
    )
    return d


def design(formula: str) -> pd.DataFrame:
    # 用全表构造一次设计矩阵，保存类别水平，供新情景预测复用。
    return patsy.dmatrix(formula, DATA, return_type="dataframe")


def fit_poisson(y: np.ndarray, X: pd.DataFrame):
    return sm.GLM(y, X, family=sm.families.Poisson()).fit()


def fit_nb_profile(
    y: np.ndarray,
    X: pd.DataFrame,
    bounds: tuple[float, float] = (0.02, 5.0),
):
    """按 profile likelihood 估计 NB2 的 alpha，再用 IRLS 估计 beta。

    NB2 的方差为 Var(Y)=mu+alpha*mu^2。alpha 只在标量上搜索，
    每个 alpha 下拟合 NB-GLM；这等价于联合最大化 (beta, alpha)。
    """
    y = np.asarray(y, dtype=float)

    def nll(log_alpha: float) -> float:
        alpha = float(np.exp(log_alpha))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.GLM(
                    y, X, family=sm.families.NegativeBinomial(alpha=alpha)
                ).fit()
            if not np.isfinite(res.llf):
                return 1e20
            return float(-res.llf)
        except Exception:
            return 1e20

    opt = minimize_scalar(
        nll,
        bounds=(math.log(bounds[0]), math.log(bounds[1])),
        method="bounded",
        options={"xatol": 1e-3},
    )
    if not opt.success:
        raise RuntimeError(f"alpha 的 profile 优化未收敛：{opt.message}")
    alpha = float(np.exp(opt.x))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.GLM(
            y, X, family=sm.families.NegativeBinomial(alpha=alpha)
        ).fit()
    if not np.isfinite(res.llf):
        raise RuntimeError("负二项模型未得到有限对数似然")
    return alpha, res


def lrt(small_res, big_res) -> tuple[float, int, float]:
    statistic = max(0.0, 2.0 * (big_res.llf - small_res.llf))
    df = len(big_res.params) - len(small_res.params)
    pvalue = float(stats.chi2.sf(statistic, df)) if df > 0 else np.nan
    return float(statistic), int(df), pvalue


def metric_block(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = actual - predicted
    return {
        "n": int(len(actual)),
        "mean_actual": float(actual.mean()),
        "mean_pred": float(predicted.mean()),
        "bias": float(predicted.mean() - actual.mean()),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "r2": float(1 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)),
    }


def label_term(term: str) -> str:
    if term == "Intercept":
        return "截距"
    if term == "yr":
        return "年份（2012 vs 2011）"
    if term == "workingday":
        return "工作日（0时基准）"
    if term == "holiday":
        return "节假日（对比非节假日）"
    if term == "temp10":
        return "气温（每增加0.1）"
    if term == "hum10":
        return "湿度（每增加0.1）"
    if term == "wind10":
        return "风速（每增加0.1）"
    if term == "humidity_zero":
        return "湿度为零标记"
    m = re.fullmatch(r"C\(mnth\)\[T\.(\d+)\]", term)
    if m:
        return f"月份 {m.group(1)}（对比1月）"
    m = re.fullmatch(r"C\(weather3\)\[T\.(\d+)\]", term)
    if m:
        return {
            "2": "雾或多云（对比晴或少云）",
            "3": "雨雪（对比晴或少云）",
        }[m.group(1)]
    m = re.fullmatch(r"C\(hr\)\[T\.(\d+)\]", term)
    if m:
        return f"钟点 {m.group(1)}时（对比0时）"
    m = re.fullmatch(r"workingday:C\(hr\)\[T\.(\d+)\]", term)
    if m:
        return f"工作日×钟点 {m.group(1)}时"
    return term


def fit_summary(name: str, alpha: float, res, n_params: int) -> dict:
    return {
        "model": name,
        "n_params": int(n_params),
        "alpha": float(alpha),
        "llf": float(res.llf),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "pearson_df": float(res.pearson_chi2 / res.df_resid),
        "deviance_df": float(res.deviance / res.df_resid),
    }


# ----------------------------- 主流程 -----------------------------
def fit_models(d: pd.DataFrame):
    print("读取数据：", DATA_PATH)
    print(
        f"样本：训练 {int(d.train.sum()):,}；验证 {int(d.valid.sum()):,}；"
        f"测试 {int(d.test.sum()):,}"
    )

    fits: dict[str, dict[str, dict]] = {target: {} for target in TARGETS}
    overdispersion_rows: list[dict] = []
    validation_rows: list[dict] = []
    lrt_rows: list[dict] = []

    for target in TARGETS:
        for name, formula in FORMULAS.items():
            X = design(formula)
            y = d[target].to_numpy(dtype=float)
            train_mask = d["train"].to_numpy()
            valid_mask = d["valid"].to_numpy()
            X_train = X.loc[train_mask]
            y_train = y[train_mask]

            poisson = fit_poisson(y_train, X_train)
            alpha, nb = fit_nb_profile(y_train, X_train)
            pred_valid = nb.predict(X.loc[valid_mask])
            valid_metrics = metric_block(y[valid_mask], pred_valid)
            fits[target][name] = {
                "poisson": poisson,
                "nb": nb,
                "alpha": alpha,
                "formula": formula,
                "metrics": valid_metrics,
            }

            overdispersion_rows.append(
                {
                    "target": target,
                    "target_name": TARGET_NAMES[target],
                    "model": name,
                    "model_name": FORMULA_NAMES[name],
                    **fit_summary(name, alpha, nb, nb.df_model + 1),
                    "poisson_pearson_df": float(
                        poisson.pearson_chi2 / poisson.df_resid
                    ),
                    "poisson_deviance_df": float(poisson.deviance / poisson.df_resid),
                }
            )
            validation_rows.append(
                {
                    "target": target,
                    "target_name": TARGET_NAMES[target],
                    "model": name,
                    "model_name": FORMULA_NAMES[name],
                    "n_params": int(nb.df_model + 1),
                    "alpha": alpha,
                    "aic": float(nb.aic),
                    "bic": float(nb.bic),
                    "val_n": int(valid_mask.sum()),
                    "val_mean_actual": valid_metrics["mean_actual"],
                    "val_mean_pred": valid_metrics["mean_pred"],
                    "val_bias": valid_metrics["bias"],
                    "val_mae": valid_metrics["mae"],
                    "val_rmse": valid_metrics["rmse"],
                    "val_r2": valid_metrics["r2"],
                }
            )

        # 嵌套检验：M0 -> M1，M1 -> M2。
        for small, big in [("M0", "M1"), ("M1", "M2")]:
            poisson_stat, df, poisson_p = lrt(
                fits[target][small]["poisson"], fits[target][big]["poisson"]
            )
            nb_stat, _, nb_p = lrt(
                fits[target][small]["nb"], fits[target][big]["nb"]
            )
            lrt_rows.append(
                {
                    "target": target,
                    "target_name": TARGET_NAMES[target],
                    "comparison": f"{small} → {big}",
                    "df": df,
                    "poisson_LR": poisson_stat,
                    "poisson_p": poisson_p,
                    "nb_LR": nb_stat,
                    "nb_p": nb_p,
                    "delta_aic_nb": float(
                        fits[target][small]["nb"].aic - fits[target][big]["nb"].aic
                    ),
                    "delta_bic_nb": float(
                        fits[target][small]["nb"].bic - fits[target][big]["nb"].bic
                    ),
                }
            )

    overdispersion = pd.DataFrame(overdispersion_rows)
    validation = pd.DataFrame(validation_rows)
    lrt_table = pd.DataFrame(lrt_rows)
    return fits, overdispersion, validation, lrt_table


def fit_final_and_predict(d: pd.DataFrame, fits):
    """在训练+验证上重拟合选定的 M2，并输出评估、系数与预测。"""
    fit_mask = (d["train"] | d["valid"]).to_numpy()
    test_mask = d["test"].to_numpy()
    final_fits: dict[str, dict] = {}
    final_stat_rows: list[dict] = []
    test_metric_rows: list[dict] = []
    coef_rows: list[dict] = []
    pred_all = d[
        ["timestamp", "dteday", "hr", "workingday", "holiday", "weather3", "split"]
    ].copy()
    pred_test = d[
        [
            "timestamp",
            "dteday",
            "hr",
            "workingday",
            "holiday",
            "weather3",
            "split",
        ]
    ].loc[test_mask].copy()

    for target in TARGETS:
        formula = FORMULAS[SELECTED[target]]
        X = design(formula)
        y = d[target].to_numpy(dtype=float)
        X_fit = X.loc[fit_mask]
        y_fit = y[fit_mask]

        alpha, res = fit_nb_profile(y_fit, X_fit)
        groups = d.loc[fit_mask, "dteday"].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_hac = sm.GLM(
                y_fit,
                X_fit,
                family=sm.families.NegativeBinomial(alpha=alpha),
            ).fit(cov_type="hac", cov_kwds={"maxlags": 24})
            res_cluster = sm.GLM(
                y_fit,
                X_fit,
                family=sm.families.NegativeBinomial(alpha=alpha),
            ).fit(cov_type="cluster", cov_kwds={"groups": groups})

        # 仅截距的 NB 模型，用于 pseudo R2；alpha 同样由 profile 估计。
        null_alpha, null_res = fit_nb_profile(
            y_fit, pd.DataFrame({"Intercept": np.ones(len(y_fit))})
        )
        pseudo_r2 = 1.0 - res.llf / null_res.llf

        pred_fit = res.predict(X_fit)
        pred_test_values = res.predict(X.loc[test_mask])
        fit_metrics = metric_block(y_fit, pred_fit)
        test_metrics = metric_block(y[test_mask], pred_test_values)
        final_fits[target] = {
            "alpha": alpha,
            "res": res,
            "res_hac": res_hac,
            "res_cluster": res_cluster,
            "pred_fit": pred_fit,
            "pred_test": pred_test_values,
            "metrics_test": test_metrics,
            "formula": formula,
            "X": X,
        }

        final_stat_rows.append(
            {
                "target": target,
                "target_name": TARGET_NAMES[target],
                "model": SELECTED[target],
                "formula": formula,
                "alpha": alpha,
                "null_alpha": null_alpha,
                "n_fit": int(fit_mask.sum()),
                "n_test": int(test_mask.sum()),
                "n_params": int(res.df_model + 1),
                "pearson_df": float(res.pearson_chi2 / res.df_resid),
                "deviance_df": float(res.deviance / res.df_resid),
                "pseudo_r2": float(pseudo_r2),
                "aic": float(res.aic),
                "bic": float(res.bic),
            }
        )

        # 同一公式的泊松模型作为基准，比较测试集预测。
        poisson_final = fit_poisson(y_fit, X_fit)
        poisson_test_metrics = metric_block(
            y[test_mask], poisson_final.predict(X.loc[test_mask])
        )
        for family, metrics, statistics in [
            (
                "Poisson",
                poisson_test_metrics,
                {
                    "alpha": np.nan,
                    "train_aic": float(poisson_final.aic),
                    "train_bic": float(poisson_final.bic),
                },
            ),
            (
                "NB2",
                test_metrics,
                {
                    "alpha": alpha,
                    "train_aic": float(res.aic),
                    "train_bic": float(res.bic),
                },
            ),
        ]:
            test_metric_rows.append(
                {
                    "target": target,
                    "target_name": TARGET_NAMES[target],
                    "family": family,
                    **statistics,
                    "test_n": metrics["n"],
                    "test_mean_actual": metrics["mean_actual"],
                    "test_mean_pred": metrics["mean_pred"],
                    "test_bias": metrics["bias"],
                    "test_mae": metrics["mae"],
                    "test_rmse": metrics["rmse"],
                    "test_r2": metrics["r2"],
                }
            )

        # 主表采用 Newey-West HAC(24) 标准误。这里的 24 是按观测顺序的 24 阶滞后，
        # 不是精确的 24 个自然小时；缺时会让部分“24 行”跨越超过 24 小时。
        # 同时保留按日期聚类的标准误，供稳健性比较。点估计仍来自 NB2 profile 拟合。
        ci_hac = res_hac.conf_int(alpha=0.05)
        for term in res.params.index:
            beta = float(res.params[term])
            coef_rows.append(
                {
                    "target": target,
                    "target_name": TARGET_NAMES[target],
                    "term": term,
                    "label": label_term(term),
                    "beta": beta,
                    "se_hac": float(res_hac.bse[term]),
                    "z_hac": float(res_hac.tvalues[term]),
                    "p": float(res_hac.pvalues[term]),
                    "irr": float(np.exp(beta)),
                    "ci_low": float(np.exp(ci_hac.loc[term, 0])),
                    "ci_high": float(np.exp(ci_hac.loc[term, 1])),
                    "se_cluster": float(res_cluster.bse[term]),
                    "p_cluster": float(res_cluster.pvalues[term]),
                }
            )

        pred_all[f"actual_{target}"] = y
        pred_all[f"pred_{target}"] = res.predict(X)
        pred_test[f"actual_{target}"] = y[test_mask]
        pred_test[f"pred_{target}"] = pred_test_values

    return (
        final_fits,
        pd.DataFrame(final_stat_rows),
        pd.DataFrame(test_metric_rows),
        pd.DataFrame(coef_rows),
        pred_all,
        pred_test,
    )


# ----------------------------- 图表与输出 -----------------------------
def setup_plot() -> str:
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (
            f
            for f in [
                "Microsoft YaHei",
                "Noto Sans CJK SC",
                "SimHei",
                "PingFang SC",
                "WenQuanYi Zen Hei",
            ]
            if f in available
        ),
        None,
    )
    if font:
        plt.rcParams.update(
            {
                "font.family": font,
                "axes.unicode_minus": False,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "pdf.fonttype": 42,
                "font.size": 10,
            }
        )
    return font or "sans-serif"


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_overdispersion(overdispersion: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    for ax, target in zip(axes, TARGETS):
        sub = overdispersion.query("target == @target").set_index("model")
        models = ["M0", "M1", "M2"]
        x = np.arange(len(models))
        pois = sub.loc[models, "poisson_pearson_df"].to_numpy()
        nb = sub.loc[models, "pearson_df"].to_numpy()
        ax.bar(x - 0.18, pois, width=0.36, color="#d8a25e", label="Poisson")
        ax.bar(x + 0.18, nb, width=0.36, color="#196c80", label="NB2")
        ax.axhline(1, color="#444444", linestyle="--", linewidth=1)
        ax.set_yscale("log")
        ax.set_xticks(x, models)
        ax.set_title(TARGET_NAMES[target])
        ax.set_xlabel("模型")
        ax.grid(axis="y", alpha=0.18)
        for i, (p, n) in enumerate(zip(pois, nb)):
            ax.text(i - 0.18, p * 1.12, f"{p:.1f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + 0.18, n * 1.12, f"{n:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylabel("Pearson χ² / 自由度（对数轴）")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("泊松模型明显过散布；NB2 的 Pearson 统计量接近 1", y=1.02)
    fig.tight_layout()
    save(fig, "01_过散布对比.png")


def plot_forest(coefs: pd.DataFrame) -> None:
    key_terms = [
        "yr",
        "holiday",
        "C(weather3)[T.2]",
        "C(weather3)[T.3]",
        "temp10",
        "hum10",
        "wind10",
    ]
    short = {
        "yr": "年份 2012",
        "holiday": "节假日",
        "C(weather3)[T.2]": "雾/多云",
        "C(weather3)[T.3]": "雨雪",
        "temp10": "气温 +0.1",
        "hum10": "湿度 +0.1",
        "wind10": "风速 +0.1",
    }
    data = coefs[coefs["term"].isin(key_terms)].copy()
    data["short"] = data["term"].map(short)
    data.to_csv(OUT / "核心系数_森林图数据.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    y_positions = np.arange(len(key_terms))[::-1]
    for offset, target in [(-0.16, "casual"), (0.16, "registered")]:
        sub = data.query("target == @target").set_index("short")
        irr = sub.loc[[short[t] for t in key_terms], "irr"].to_numpy()
        low = sub.loc[[short[t] for t in key_terms], "ci_low"].to_numpy()
        high = sub.loc[[short[t] for t in key_terms], "ci_high"].to_numpy()
        ax.errorbar(
            irr,
            y_positions + offset,
            xerr=[irr - low, high - irr],
            fmt="o",
            color=COLORS[target],
            label=TARGET_NAMES[target],
            capsize=3,
            markersize=5,
        )
    ax.axvline(1, color="#444444", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(
        ticker.FixedLocator([0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0])
    )
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_yticks(y_positions, [short[t] for t in key_terms])
    ax.set_xlabel("IRR（95% CI，对数轴）")
    ax.set_title("核心系数：调整后的租赁量风险比")
    ax.grid(axis="x", which="both", alpha=0.18)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "02_核心系数森林图.png")


def build_grid(formula: str, d: pd.DataFrame) -> pd.DataFrame:
    """按模型设计矩阵的类别水平生成 0–23 时的反事实情景。"""
    rows = []
    for work in [0, 1]:
        for hour in range(24):
            rows.append(
                {
                    "yr": 1,
                    "mnth": 6,
                    "workingday": work,
                    "holiday": 0,
                    "weather3": 1,
                    "temp10": 5.0,
                    "hum10": 6.3,
                    "wind10": 1.9,
                    "humidity_zero": 0,
                    "hr": hour,
                }
            )
    grid = pd.DataFrame(rows)
    X_full = design(formula)
    X_grid = patsy.build_design_matrices(
        [X_full.design_info], grid, return_type="dataframe"
    )[0]
    return X_grid


def plot_adjusted_hours(final_fits, d: pd.DataFrame) -> None:
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    for ax, target in zip(axes, TARGETS):
        formula = final_fits[target]["formula"]
        X_grid = build_grid(formula, d)
        mu = final_fits[target]["res"].predict(X_grid)
        work = X_grid.index.to_numpy() // 24
        # build_grid 先生成 work=0 的24行，再生成 work=1 的24行。
        for label, mask, style in [
            ("非工作日", work == 0, "--"),
            ("工作日", work == 1, "-"),
        ]:
            ax.plot(
                np.arange(24),
                mu[mask],
                linestyle=style,
                marker="o",
                markersize=2.4,
                color=COLORS[target],
                label=label,
            )
        ax.set_title(TARGET_NAMES[target])
        ax.set_xlabel("钟点")
        ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
        ax.grid(axis="y", alpha=0.18)
        row = pd.DataFrame(
            {
                "target": target,
                "work": np.repeat([0, 1], 24),
                "hour": np.tile(np.arange(24), 2),
                "pred": mu,
            }
        )
        rows.append(row)
    axes[0].set_ylabel("调整后的平均租赁量（次/小时）")
    axes[1].legend(frameon=False, loc="upper left")
    fig.suptitle(
        "调整后的小时曲线（2012年6月、晴天、气温/湿度/风速取均值）", y=1.02
    )
    fig.tight_layout()
    save(fig, "03_调整后小时曲线.png")
    pd.concat(rows).to_csv(
        OUT / "调整后小时预测.csv", index=False, encoding="utf-8-sig"
    )


def plot_test_daily(pred_test: pd.DataFrame) -> None:
    daily = (
        pred_test.groupby("dteday")[
            ["actual_casual", "pred_casual", "actual_registered", "pred_registered"]
        ]
        .agg(["sum", "size"])
        .reset_index()
    )
    # 使用“每个有效观测小时的平均值”，避免 10 月 29–30 日观测不完整时,
    # 日总量被缺失小时机械拉低。
    daily = pd.DataFrame(
        {
            "dteday": daily["dteday"],
            "observed_hours": daily[("actual_casual", "size")],
            "actual_casual": daily[("actual_casual", "sum")]
            / daily[("actual_casual", "size")],
            "pred_casual": daily[("pred_casual", "sum")]
            / daily[("pred_casual", "size")],
            "actual_registered": daily[("actual_registered", "sum")]
            / daily[("actual_registered", "size")],
            "pred_registered": daily[("pred_registered", "sum")]
            / daily[("pred_registered", "size")],
        }
    )
    daily["complete_day"] = daily["observed_hours"] >= 20
    # 观测不足 20 小时的日子不连入折线，以免把“只观测到 1 小时”误读为需求骤降。
    value_cols = [
        "actual_casual",
        "pred_casual",
        "actual_registered",
        "pred_registered",
    ]
    daily.loc[~daily["complete_day"], value_cols] = np.nan
    daily.to_csv(OUT / "测试期日强度.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), sharex=True)
    storm_lo = pd.Timestamp("2012-10-29")
    storm_hi = pd.Timestamp("2012-10-31")
    for ax, target in zip(axes, TARGETS):
        ax.axvspan(storm_lo, storm_hi, color="#999999", alpha=0.13)
        ax.plot(
            daily["dteday"],
            daily[f"actual_{target}"],
            color="#9a9a9a",
            linewidth=1,
            label="实际",
        )
        ax.plot(
            daily["dteday"],
            daily[f"pred_{target}"],
            color=COLORS[target],
            linewidth=1,
            label="NB2 预测",
        )
        ax.set_title(TARGET_NAMES[target])
        ax.set_ylabel("日均每小时租赁量（次/小时）")
        ax.grid(axis="y", alpha=0.18)
        ax.legend(frameon=False, loc="upper right")
    fig.autofmt_xdate(rotation=25)
    fig.suptitle(
        "测试期（2012-10 至 2012-12）日均小时租赁量；灰带为观测不完整、未连线的 10月29–30日",
        y=1.02,
    )
    fig.tight_layout()
    save(fig, "04_测试期日强度.png")


def randomized_quantile_residuals(
    y: np.ndarray, mu: np.ndarray, alpha: float
) -> np.ndarray:
    """NB2 的离散随机分位残差；用于 QQ 图，不能当作连续正态残差。"""
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-12)
    size = 1.0 / alpha
    prob = size / (size + mu)
    upper = stats.nbinom.cdf(y, size, prob)
    lower = stats.nbinom.cdf(y - 1, size, prob)
    u = lower + RNG.uniform(size=len(y)) * (upper - lower)
    u = np.clip(u, 1e-10, 1 - 1e-10)
    return stats.norm.ppf(u)


def test_period_sensitivity(pred_test: pd.DataFrame) -> None:
    """风暴日观测不完整；另给出剔除 10 月 29–30 日后的测试指标。"""
    rows = []
    for target in TARGETS:
        for label, sub in [
            ("全部测试期", pred_test),
            (
                "剔除10月29-30日",
                pred_test[
                    ~pred_test["dteday"].isin(
                        pd.to_datetime(["2012-10-29", "2012-10-30"])
                    )
                ],
            ),
        ]:
            metrics = metric_block(
                sub[f"actual_{target}"], sub[f"pred_{target}"]
            )
            rows.append(
                {
                    "target": target,
                    "target_name": TARGET_NAMES[target],
                    "样本": label,
                    "n": metrics["n"],
                    "mean_actual": metrics["mean_actual"],
                    "mean_pred": metrics["mean_pred"],
                    "bias": metrics["bias"],
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "r2": metrics["r2"],
                }
            )
    pd.DataFrame(rows).to_csv(
        OUT / "测试期敏感性.csv", index=False, encoding="utf-8-sig"
    )


def clock_lag_correlation(
    q: np.ndarray, timestamps: pd.Series, hours: int
) -> tuple[float, int]:
    """按时间戳精确配对：当前时刻与 t-hours 时刻的残差相关。"""
    series = pd.Series(q, index=pd.to_datetime(timestamps)).sort_index()
    lagged = series.shift(freq=pd.Timedelta(hours=hours)).rename("lagged")
    pair = series.to_frame("current").join(lagged, how="inner").dropna()
    return float(pair["current"].corr(pair["lagged"])), int(len(pair))


def residual_diagnostics(final_fits, d: pd.DataFrame) -> pd.DataFrame:
    fit_mask = (d["train"] | d["valid"]).to_numpy()
    fit_timestamps = d.loc[fit_mask, "timestamp"].reset_index(drop=True)
    # 按观测顺序相隔 24 行，与按时间戳精确相隔 24 小时不是同一件事；
    # 缺时会拉长前者的实际时间间隔。
    row_gap_hours = (
        fit_timestamps.iloc[24:].to_numpy()
        - fit_timestamps.iloc[:-24].to_numpy()
    ) / np.timedelta64(1, "h")
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
    for ax, target in zip(axes, TARGETS):
        y = d.loc[fit_mask, target].to_numpy(dtype=float)
        q = randomized_quantile_residuals(
            y,
            final_fits[target]["pred_fit"],
            final_fits[target]["alpha"],
        )
        ax.scatter(
            stats.norm.ppf(np.linspace(0.002, 0.998, 400)),
            np.sort(q)[np.linspace(0, len(q) - 1, 400).astype(int)],
            s=8,
            alpha=0.45,
            color=COLORS[target],
        )
        ax.plot([-3.5, 3.5], [-3.5, 3.5], color="#444444", linestyle="--", linewidth=1)
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-5, 5)
        ax.set_title(TARGET_NAMES[target])
        ax.set_xlabel("标准正态理论分位数")
        ax.set_ylabel("随机分位残差")
        ax.grid(alpha=0.16)
        clock1, clock1_pairs = clock_lag_correlation(q, fit_timestamps, 1)
        clock24, clock24_pairs = clock_lag_correlation(q, fit_timestamps, 24)
        rows.append(
            {
                "target": target,
                "mean": float(q.mean()),
                "sd": float(q.std(ddof=1)),
                "skew": float(stats.skew(q)),
                "kurtosis": float(stats.kurtosis(q)),
                "row_lag1_acf": float(np.corrcoef(q[:-1], q[1:])[0, 1]),
                "row_lag24_acf": float(np.corrcoef(q[:-24], q[24:])[0, 1]),
                "clock_lag1_acf": clock1,
                "clock_lag24_acf": clock24,
                "row_lag24_pairs": int(len(q) - 24),
                "row_lag24_exact24h_pairs": int((row_gap_hours == 24).sum()),
                "row_lag24_nonexact_pairs": int((row_gap_hours != 24).sum()),
                "clock_lag1_pairs": clock1_pairs,
                "clock_lag24_pairs": clock24_pairs,
            }
        )
    fig.suptitle("NB2 随机分位残差 QQ 图（拟合期）", y=1.02)
    fig.tight_layout()
    save(fig, "05_残差QQ图.png")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "残差诊断.csv", index=False, encoding="utf-8-sig")
    return out


def zero_humidity_sensitivity(d: pd.DataFrame, coefs: pd.DataFrame) -> None:
    fit_mask = ((d["train"] | d["valid"]) & d["humidity_zero"].eq(0)).to_numpy()
    rows = []
    for target in TARGETS:
        X = design(SENS_FORMULA)
        y = d[target].to_numpy(dtype=float)
        alpha, res = fit_nb_profile(y[fit_mask], X.loc[fit_mask])
        for term, beta in res.params.items():
            item = coefs.query("target == @target and term == @term")
            if item.empty:
                continue
            main_irr = float(item.iloc[0]["irr"])
            sens_irr = float(np.exp(beta))
            rows.append(
                {
                    "target": target,
                    "term": term,
                    "label": label_term(term),
                    "main_irr": main_irr,
                    "sens_excl_zero_irr": sens_irr,
                    "pct_change": 100 * (sens_irr / main_irr - 1),
                    "sens_alpha": alpha,
                }
            )
    pd.DataFrame(rows).to_csv(
        OUT / "敏感性_剔除零湿度.csv", index=False, encoding="utf-8-sig"
    )


def write_metadata(
    d: pd.DataFrame,
    final_stats: pd.DataFrame,
    test_metrics: pd.DataFrame,
    coefs: pd.DataFrame,
    overdispersion: pd.DataFrame,
    lrt_table: pd.DataFrame,
) -> None:
    payload = {
        "analysis": "成员B：casual/registered 的 NB2 计数回归",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data": {
            "path": DATA_PATH.name,
            "rows": int(len(d)),
            "date_min": str(d["timestamp"].min()),
            "date_max": str(d["timestamp"].max()),
        },
        "split": {
            "train": "2011-01-01 至 2012-06-30",
            "validation": "2012-07-01 至 2012-09-30",
            "test": "2012-10-01 至 2012-12-31",
            "n_train": int(d["train"].sum()),
            "n_valid": int(d["valid"].sum()),
            "n_test": int(d["test"].sum()),
        },
        "formulas": FORMULAS,
        "selected_model": SELECTED,
        "weather_mapping": {
            "1": "晴或少云",
            "2": "雾或多云",
            "3": "雨雪（weathersit 3和4合并）",
        },
        "reference_levels": {
            "weather3": "1（晴或少云）",
            "mnth": "1（1月）",
            "hr": "0（0时）",
            "workingday": "0（非工作日）",
            "holiday": "0（非节假日）",
            "yr": "0（2011）",
        },
        "link": "log",
        "nb2_variance": "Var(Y)=mu+alpha*mu^2",
        "hac": {
            "cov_type": "hac",
            "maxlags_rows": 24,
            "note": "24 是按观测顺序的 24 阶滞后，不是精确的 24 个自然小时；缺时会使部分 24 行间隔超过 24 小时。按时间戳精确配对的 1 小时、24 小时残差相关见 残差诊断.csv。",
        },
        "model_selection_note": "最终选择主要依据训练/验证集的 AIC、BIC、嵌套 LR 和验证 MAE。开发过程中曾查看测试集上的 M1/M2 对照，因此测试期不是完全盲测，最终测试指标可能略有探索性乐观偏差。",
        "models": {},
    }
    for target in TARGETS:
        stat = final_stats.query("target == @target").iloc[0]
        model = {
            "formula": stat["formula"],
            "alpha": float(stat["alpha"]),
            "n_fit": int(stat["n_fit"]),
            "n_test": int(stat["n_test"]),
            "coefficients": coefs.query("target == @target")[
                [
                    "term",
                    "label",
                    "beta",
                    "se_hac",
                    "p",
                    "irr",
                    "ci_low",
                    "ci_high",
                ]
            ].to_dict(orient="records"),
            "test_metrics": test_metrics.query(
                "target == @target and family == 'NB2'"
            ).iloc[0].to_dict(),
        }
        payload["models"][target] = model
    (OUT / "模型参数.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None, help="hour_clean.csv 或 hour.csv 的路径")
    args = parser.parse_args()

    global DATA, DATA_PATH, OUT
    DATA_PATH = resolve_data(args.data)
    OUT = ROOT / "results"
    OUT.mkdir(exist_ok=True)
    DATA = load_hourly(DATA_PATH)
    font = setup_plot()
    print("绘图字体：", font)

    fits, overdispersion, validation, lrt_table = fit_models(DATA)
    (
        final_fits,
        final_stats,
        test_metrics,
        coefs,
        pred_all,
        pred_test,
    ) = fit_final_and_predict(DATA, fits)

    # 写出表格。
    overdispersion.to_csv(
        OUT / "过散布诊断.csv", index=False, encoding="utf-8-sig"
    )
    validation.to_csv(
        OUT / "模型比较_验证集.csv", index=False, encoding="utf-8-sig"
    )
    lrt_table.to_csv(OUT / "嵌套模型检验.csv", index=False, encoding="utf-8-sig")
    final_stats.to_csv(OUT / "最终拟合优度.csv", index=False, encoding="utf-8-sig")
    test_metrics.to_csv(OUT / "最终测试集指标.csv", index=False, encoding="utf-8-sig")
    coefs.to_csv(OUT / "系数表_长表.csv", index=False, encoding="utf-8-sig")
    pred_all.to_csv(OUT / "全样本预测.csv", index=False, encoding="utf-8-sig")
    pred_test.to_csv(OUT / "测试集预测.csv", index=False, encoding="utf-8-sig")

    # 宽表：同一行并排放置散客与注册用户的 IRR/区间/p 值。
    terms = coefs.query("target == 'casual'")["term"].tolist()
    wide_rows = []
    for term in terms:
        cas = coefs.query("target == 'casual' and term == @term").iloc[0]
        reg = coefs.query("target == 'registered' and term == @term").iloc[0]
        wide_rows.append(
            {
                "term": term,
                "label": cas["label"],
                "casual_IRR": cas["irr"],
                "casual_CI_low": cas["ci_low"],
                "casual_CI_high": cas["ci_high"],
                "casual_p": cas["p"],
                "registered_IRR": reg["irr"],
                "registered_CI_low": reg["ci_low"],
                "registered_CI_high": reg["ci_high"],
                "registered_p": reg["p"],
                "IRR_ratio_casual_over_registered": cas["irr"] / reg["irr"],
            }
        )
    wide = pd.DataFrame(wide_rows)
    wide.to_csv(OUT / "系数表_宽表.csv", index=False, encoding="utf-8-sig")

    # 给成员C原型的导入表：按C README 建议的列，UTF-8 无 BOM、尽量不用引号。
    prototype = wide.rename(
        columns={
            "label": "变量",
            "casual_IRR": "散客IRR",
            "registered_IRR": "注册IRR",
            "casual_CI_low": "散客区间下限",
            "casual_CI_high": "散客区间上限",
            "registered_CI_low": "注册区间下限",
            "registered_CI_high": "注册区间上限",
            "casual_p": "散客p",
            "registered_p": "注册p",
        }
    )[
        [
            "变量",
            "散客IRR",
            "注册IRR",
            "散客区间下限",
            "散客区间上限",
            "注册区间下限",
            "注册区间上限",
            "散客p",
            "注册p",
        ]
    ]
    prototype.to_csv(
        OUT / "原型导入_系数表.csv",
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
    )

    # 图与诊断。
    plot_overdispersion(overdispersion)
    plot_forest(coefs)
    plot_adjusted_hours(final_fits, DATA)
    plot_test_daily(pred_test)
    test_period_sensitivity(pred_test)
    residual_diagnostics(final_fits, DATA)
    zero_humidity_sensitivity(DATA, coefs)
    write_metadata(
        DATA, final_stats, test_metrics, coefs, overdispersion, lrt_table
    )

    # 给终端一个简短摘要。
    print("\n选定模型：", SELECTED)
    print("\n最终拟合优度：")
    print(
        final_stats[
            [
                "target_name",
                "alpha",
                "pearson_df",
                "deviance_df",
                "pseudo_r2",
                "aic",
                "bic",
            ]
        ].to_string(index=False)
    )
    print("\n最终测试集指标：")
    print(
        test_metrics[
            [
                "target_name",
                "family",
                "test_bias",
                "test_mae",
                "test_rmse",
                "test_r2",
            ]
        ].to_string(index=False)
    )
    print("\n输出目录：", OUT)


if __name__ == "__main__":
    main()
