from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def run_bridge_screening(bridge_candidates: pd.DataFrame, top_k: int = 20) -> dict[str, pd.DataFrame]:
    if bridge_candidates.empty:
        return {"screening": pd.DataFrame(), "multivariate": pd.DataFrame()}
    df = bridge_candidates.copy()
    if "target_pgb_vabk" not in df.columns:
        return {"screening": pd.DataFrame(), "multivariate": pd.DataFrame()}

    rows = []
    for uid, grp in df.groupby("series_uid", dropna=False):
        if grp["target_pgb_vabk"].notna().sum() < 8:
            continue
        x = grp["annualized_monthly_mean"]
        y = grp["target_pgb_vabk"]
        aligned = pd.concat([x, y], axis=1).dropna()
        if len(aligned) < 8:
            continue
        corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
        rows.append(
            {
                "series_uid": uid,
                "series_name": grp["series_name"].iloc[0],
                "n_obs": len(aligned),
                "corr": float(corr) if pd.notna(corr) else np.nan,
            }
        )
    screening = pd.DataFrame(rows)
    if screening.empty:
        return {"screening": screening, "multivariate": pd.DataFrame()}
    screening["corr_abs"] = screening["corr"].abs()
    screening = screening.sort_values("corr_abs", ascending=False).reset_index(drop=True)

    top = screening.head(top_k)["series_uid"].tolist()
    pivot = (
        df[df["series_uid"].isin(top)]
        .pivot_table(index="year", columns="series_uid", values="annualized_monthly_mean", aggfunc="mean")
        .sort_index()
    )
    target = df.groupby("year")["target_pgb_vabk"].mean().sort_index()
    mat = pivot.merge(target.rename("target"), left_index=True, right_index=True, how="inner").dropna()
    if len(mat) < 8:
        return {"screening": screening, "multivariate": pd.DataFrame()}
    X = sm.add_constant(mat.drop(columns=["target"]))
    y = mat["target"]
    model = sm.OLS(y, X).fit()

    coefs = (
        pd.DataFrame({"series_uid": model.params.index, "coef": model.params.values, "pvalue": model.pvalues.values})
        .reset_index(drop=True)
    )
    coefs["r2"] = model.rsquared
    coefs["n_obs"] = len(mat)
    return {"screening": screening, "multivariate": coefs}

