"""成员B：合并后补充的组间系数差异检验。

按成员 C/组长在最终报告表 9 和附录 B 采用的口径：
1. 固定两组 NB2 的 alpha，使用 B 最终 M2 的系数；
2. 用观测信息矩阵的逆乘逐小时得分（影响函数）；
3. 按时间戳对齐两组影响函数后相减；
4. 用 Bartlett 权重估计系数差的长期协方差：主结果按观测顺序 24 阶，
   稳健性按 168 阶。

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
    TARGET_NAMES,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=None, help="hour_clean.csv 或 hour.csv 的路径")
    args = parser.parse_args()

    data_path = resolve_data(args.data)
    OUT.mkdir(exist_ok=True)
    d = load_hourly(data_path)
    fit_mask = (d["train"] | d["valid"]).to_numpy()
    fitted = d.loc[fit_mask].reset_index(drop=True)
    n_fit = int(fit_mask.sum())

    meta = json.loads((OUT / "模型参数.json").read_text(encoding="utf-8"))
    if meta.get("selected_model") != SELECTED:
        raise ValueError("模型参数.json 中的选中模型与 train_regression.py 不一致")

    models = {}
    for target in TARGETS:
        saved = meta["models"][target]
        alpha = float(saved["alpha"])
        terms = [c["term"] for c in saved["coefficients"]]
        beta = np.array([c["beta"] for c in saved["coefficients"]], dtype=float)
        X = patsy.dmatrix(FORMULAS[SELECTED[target]], fitted, return_type="dataframe")
        if list(X.columns) != terms:
            raise ValueError(f"{target} 的设计矩阵列顺序与模型参数.json 不一致")
        Xv = X.to_numpy(dtype=float)
        y = fitted[target].to_numpy(dtype=float)
        mu = np.exp(Xv @ beta)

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
            "influence": influence,
            "score_sum_max_abs": float(np.abs(score.sum(axis=0)).max()),
        }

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
        "method": "fixed-alpha NB2 M2; observed-information inverse times hourly score; paired score difference; Bartlett HAC",
        "n_fit": n_fit,
        "lags_rows": [24, 168],
        "cov_type": "observed information, influence-function HAC",
        "alpha": {t: models[t]["alpha"] for t in TARGETS},
        "score_sum_max_abs": {
            t: models[t]["score_sum_max_abs"] for t in TARGETS
        },
        "note": "HAC(24) 的 24 是按观测顺序的 24 阶滞后，不是精确 24 个自然小时；缺时会使部分 24 行间隔超过 24 小时。",
        "rows": rows,
    }
    (OUT / "组间系数差异_元数据.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
