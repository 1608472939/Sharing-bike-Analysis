"""成员B：合并后补充的组间系数差异检验（采用配对 HAC 标准误的 Wald 检验）。

按成员 C/组长在最终报告表 9 和附录 B 采用的口径：
1. 固定两组 NB2 的 alpha，使用 B 最终 M2 的系数；
2. 用观测信息矩阵的逆乘逐小时得分（影响函数）；
3. 按时间戳对齐两组影响函数后相减；
4. 用 Bartlett 权重估计系数差的长期协方差：主结果按观测顺序 24 阶，
   稳健性按 168 阶。
5. 用 z = Δβ / SE_HAC 做双侧 Wald 检验；同时按时间戳核对
   `全样本预测.csv` 中的实际值与重算预测值，防止数据与模型参数错配。

运行：
    python code/group_difference.py
    python code/group_difference.py --data ../成员A/data/hour_clean.csv
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import patsy
from scipy import stats

from train_regression import (
    FORMULAS,
    ROOT,
    SELECTED,
    TARGETS,
    load_hourly,
    resolve_data,
)

OUT = ROOT / "results"
INPUT_GROUPS = [
    ("C(weather3)[T.3]", "雨雪相对晴或少云"),
    ("temp10", "归一化气温升高 0.1"),
]


def hac_covariance(influence: np.ndarray, maxlags: int) -> np.ndarray:
    """Bartlett 权重 HAC，滞后单位是影响函数的观测行顺序。"""
    n = len(influence)
    gamma0 = influence.T @ influence / n
    long_run = gamma0.copy()
    for lag in range(1, maxlags + 1):
        weight = 1.0 - lag / (maxlags + 1)
        gamma = influence[lag:].T @ influence[:-lag] / n
        long_run += weight * (gamma + gamma.T)
    # beta_hat-beta 是影响函数之和；其协方差是长期协方差的 n 倍。
    return long_run * n


def validate_reference(
    d: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    meta: dict,
    fit_mask: np.ndarray,
) -> dict:
    """在写任何结果前，核对数据、模型参数和 `全样本预测.csv` 是否匹配。"""
    reference_path = OUT / "全样本预测.csv"
    if not reference_path.exists():
        raise FileNotFoundError(
            "缺少 results/全样本预测.csv；请先运行 train_regression.py，再运行本脚本。"
        )
    reference = pd.read_csv(
        reference_path, encoding="utf-8-sig", parse_dates=["timestamp"]
    )
    required = ["timestamp", "split"] + [
        col for target in TARGETS for col in (f"actual_{target}", f"pred_{target}")
    ]
    missing = [col for col in required if col not in reference.columns]
    if missing:
        raise ValueError(f"全样本预测.csv 缺少列：{missing}")
    if len(reference) != len(d):
        raise ValueError(
            f"数据与全样本预测.csv 行数不一致：{len(d)} vs {len(reference)}。"
        )
    if not pd.to_datetime(reference["timestamp"]).reset_index(drop=True).equals(
        pd.to_datetime(d["timestamp"]).reset_index(drop=True)
    ):
        raise ValueError("数据与全样本预测.csv 的时间戳顺序不一致。")
    if not np.array_equal(
        reference["split"].astype(str).to_numpy(), d["split"].astype(str).to_numpy()
    ):
        raise ValueError("数据与全样本预测.csv 的样本切分不一致。")

    validation = {"reference": reference_path.name, "rows_checked": int(len(d))}
    for target in TARGETS:
        if int(meta["models"][target]["n_fit"]) != int(fit_mask.sum()):
            raise ValueError(
                f"{target} 的 n_fit 与模型参数.json 不一致；请用同一份数据重训。"
            )
        actual_ref = reference[f"actual_{target}"].to_numpy()
        actual_data = d[target].to_numpy()
        if not np.array_equal(actual_ref, actual_data):
            raise ValueError(
                f"{target} 的实际值与全样本预测.csv 不一致；请确认使用同一份数据，"
                "并重新运行 train_regression.py 后再运行本脚本。"
            )
        pred_ref = reference[f"pred_{target}"].to_numpy(dtype=float)
        max_abs_diff = float(np.max(np.abs(pred_ref - predictions[target])))
        if not np.allclose(pred_ref, predictions[target], rtol=1e-7, atol=1e-7):
            raise ValueError(
                f"{target} 的重算预测值与全样本预测.csv 不一致（最大绝对差 "
                f"{max_abs_diff:.6g}）；模型参数、数据与预测文件不匹配，"
                "请用同一份数据重新运行 train_regression.py。"
            )
        validation[target] = {
            "actual_all_match": True,
            "max_abs_pred_diff": max_abs_diff,
        }
    return validation


def validate_alpha(meta: dict) -> dict:
    """在计算影响函数前核对两组 alpha：有限正数且与最终拟合表一致。"""
    fit_path = OUT / "最终拟合优度.csv"
    if not fit_path.exists():
        raise FileNotFoundError(
            "缺少 results/最终拟合优度.csv；请先运行 train_regression.py。"
        )
    fit = pd.read_csv(fit_path, encoding="utf-8-sig")
    required = ["target", "model", "alpha"]
    missing = [col for col in required if col not in fit.columns]
    if missing:
        raise ValueError(f"最终拟合优度.csv 缺少列：{missing}")

    checked = {}
    for target in TARGETS:
        raw_alpha = meta["models"][target]["alpha"]
        try:
            alpha = float(raw_alpha)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{target} 的 alpha 无法转为数值（原始值 {raw_alpha!r}）；"
                "请重新运行 train_regression.py。"
            ) from exc
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError(
                f"{target} 的 alpha 必须是有限正数（当前 {raw_alpha!r}）；"
                "请重新运行 train_regression.py。"
            )

        matched = fit[
            fit["target"].astype(str).eq(target)
            & fit["model"].astype(str).eq(SELECTED[target])
        ]
        if len(matched) != 1:
            raise ValueError(
                f"最终拟合优度.csv 中 target={target!r}、model={SELECTED[target]!r} "
                f"应唯一对应一行，实际 {len(matched)} 行。"
            )
        raw_ref = matched.iloc[0]["alpha"]
        try:
            reference_alpha = float(raw_ref)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"最终拟合优度.csv 中 {target} 的 alpha 无法转为数值（{raw_ref!r}）。"
            ) from exc
        if not np.isfinite(reference_alpha) or reference_alpha <= 0:
            raise ValueError(
                f"最终拟合优度.csv 中 {target} 的 alpha 必须是有限正数（{raw_ref!r}）。"
            )
        if not np.isclose(alpha, reference_alpha, rtol=1e-8, atol=1e-12):
            raise ValueError(
                f"{target} 的 alpha={alpha:.12g} 与最终拟合优度.csv 中的 "
                f"{reference_alpha:.12g} 不一致（rtol=1e-8, atol=1e-12）；"
                "模型参数.json 与最终拟合结果不匹配，请重新运行 train_regression.py。"
            )
        checked[target] = float(alpha)
    return {
        "source": fit_path.name,
        "rtol": 1e-8,
        "atol": 1e-12,
        "alpha": checked,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None, help="hour_clean.csv 或 hour.csv 的路径")
    args = parser.parse_args()

    data_path = resolve_data(args.data)
    OUT.mkdir(exist_ok=True)
    d = load_hourly(data_path)
    fit_mask = (d["train"] | d["valid"]).to_numpy()
    n_fit = int(fit_mask.sum())

    meta = json.loads((OUT / "模型参数.json").read_text(encoding="utf-8"))
    if meta.get("selected_model") != SELECTED:
        raise ValueError("模型参数.json 中的选中模型与 train_regression.py 不一致")
    alpha_validation = validate_alpha(meta)

    models = {}
    for target in TARGETS:
        saved = meta["models"][target]
        alpha = float(saved["alpha"])
        terms = [c["term"] for c in saved["coefficients"]]
        beta = np.array([c["beta"] for c in saved["coefficients"]], dtype=float)
        X = patsy.dmatrix(FORMULAS[SELECTED[target]], d, return_type="dataframe")
        if list(X.columns) != terms:
            raise ValueError(f"{target} 的设计矩阵列顺序与模型参数.json 不一致")
        Xv_full = X.to_numpy(dtype=float)
        mu_full = np.exp(Xv_full @ beta)
        Xv = Xv_full[fit_mask]
        y = d.loc[fit_mask, target].to_numpy(dtype=float)
        mu = mu_full[fit_mask]

        # 观测信息矩阵：NB2 对数似然对 beta 的负 Hessian。
        weights = mu * (1.0 + alpha * y) / (1.0 + alpha * mu) ** 2
        observed_info = Xv.T @ (weights[:, None] * Xv)

        # NB2 的 beta 得分：x_i (y_i - mu_i) / (1 + alpha mu_i)。
        score = Xv * ((y - mu) / (1.0 + alpha * mu))[:, None]
        # 影响函数：IF_i = I_obs^{-1} s_i；用 solve 而非显式求逆。
        influence = np.linalg.solve(observed_info, score.T).T
        models[target] = {
            "alpha": alpha,
            "beta": beta,
            "terms": terms,
            "mu_full": mu_full,
            "influence": influence,
            "score_sum_max_abs": float(np.abs(score.sum(axis=0)).max()),
        }

    validation = validate_reference(
        d,
        {target: models[target]["mu_full"] for target in TARGETS},
        meta,
        fit_mask,
    )

    delta_if = models["casual"]["influence"] - models["registered"]["influence"]
    cov24 = hac_covariance(delta_if, maxlags=24)
    cov168 = hac_covariance(delta_if, maxlags=168)
    terms = models["casual"]["terms"]
    if terms != models["registered"]["terms"]:
        raise ValueError("两套模型的设计列不一致")

    rows = []
    for term, label in INPUT_GROUPS:
        i = terms.index(term)
        delta = float(models["casual"]["beta"][i] - models["registered"]["beta"][i])
        se24 = float(np.sqrt(cov24[i, i]))
        se168 = float(np.sqrt(cov168[i, i]))
        z24 = delta / se24
        z168 = delta / se168
        rows.append(
            {
                "因素": label,
                "term": term,
                "散客beta": float(models["casual"]["beta"][i]),
                "注册beta": float(models["registered"]["beta"][i]),
                "delta_beta": delta,
                "散客IRR": float(np.exp(models["casual"]["beta"][i])),
                "注册IRR": float(np.exp(models["registered"]["beta"][i])),
                "IRR比值_散客除以注册": float(np.exp(delta)),
                "SE_HAC24": se24,
                "CI下限_HAC24": float(np.exp(delta - 1.96 * se24)),
                "CI上限_HAC24": float(np.exp(delta + 1.96 * se24)),
                "p_HAC24": float(2.0 * stats.norm.sf(abs(z24))),
                "SE_HAC168": se168,
                "CI下限_HAC168": float(np.exp(delta - 1.96 * se168)),
                "CI上限_HAC168": float(np.exp(delta + 1.96 * se168)),
                "p_HAC168": float(2.0 * stats.norm.sf(abs(z168))),
                "n_fit": n_fit,
                "lag_unit": "obs_row",
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "组间系数差异.csv", index=False, encoding="utf-8-sig")
    payload = {
        "method": "two-sided Wald test using paired HAC standard errors; fixed-alpha NB2 M2; observed-information inverse times hourly score; Bartlett HAC",
        "n_fit": n_fit,
        "lags_rows": [24, 168],
        "cov_type": "observed information, influence-function HAC",
        "alpha": {t: models[t]["alpha"] for t in TARGETS},
        "score_sum_max_abs": {
            t: models[t]["score_sum_max_abs"] for t in TARGETS
        },
        "validation": validation,
        "alpha_validation": alpha_validation,
        "note": "HAC(24) 的 24 是按观测顺序的 24 阶滞后，不是精确 24 个自然小时；缺时会使部分 24 行间隔超过 24 小时。",
        "rows": rows,
    }
    (OUT / "组间系数差异_元数据.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
