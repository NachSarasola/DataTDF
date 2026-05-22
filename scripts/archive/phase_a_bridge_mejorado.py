"""Fase A: Bridge Mejorado - Evaluación OOS de esquemas de pesos."""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

ROOT = Path("C:/Users/Usuario/Desktop/Análisis PEP - BEM")

def load_data():
    imaef = pd.read_parquet(ROOT / "data/analytics/imaef_monthly.parquet")
    imaef.index = pd.to_datetime(imaef.index)
    pgb = pd.read_parquet(ROOT / "data/analytics/target_pgb_annual.parquet")
    pgb.index = pd.to_datetime(pgb.index)
    return imaef, pgb

def get_annual_data(imaef, pgb):
    imaef_annual = imaef.groupby(imaef.index.year).mean()
    pgb_annual = pgb[["pgb_growth"]].dropna()
    common_years = imaef_annual.index.intersection(pgb_annual.index.year)
    imaef_a = imaef_annual.loc[common_years]
    pgb_a = pgb_annual.loc[pgb_annual.index.year.isin(common_years)]
    years = common_years.tolist()
    return imaef_a, pgb_a, years

def compute_weight_schemes(imaef_a, pgb_a):
    current = {"demanda_interna": 0.3932, "turismo": 0.0800, "industria_hidrocarburos": 0.5268}
    pgb_w = {"demanda_interna": 0.4200, "turismo": 0.0174, "industria_hidrocarburos": 0.5627}
    corrs = {}
    for col in ["factor_demanda_interna", "factor_turismo", "factor_industria_hidrocarburos"]:
        corrs[col.replace("factor_", "")] = abs(np.corrcoef(imaef_a[col].values, pgb_a["pgb_growth"].values)[0, 1])
    total = sum(corrs.values())
    emp = {k: v/total for k, v in corrs.items()}
    print(f"{'Esquema':<20} {'Demanda':<12} {'Turismo':<12} {'Industria':<12}")
    print("-" * 56)
    print(f"{'PGB Sectorial':<20} {pgb_w['demanda_interna']:<12.4f} {pgb_w['turismo']:<12.4f} {pgb_w['industria_hidrocarburos']:<12.4f}")
    print(f"{'Empírico (corr)':<20} {emp['demanda_interna']:<12.4f} {emp['turismo']:<12.4f} {emp['industria_hidrocarburos']:<12.4f}")
    print(f"{'Híbrido (actual)':<20} {current['demanda_interna']:<12.4f} {current['turismo']:<12.4f} {current['industria_hidrocarburos']:<12.4f}")
    return {"pgb_sectorial": pgb_w, "empirical": emp, "hybrid": current}

def analyze_breaks(imaef_a, pgb_a, years):
    dummies = pd.DataFrame(index=range(len(years)))
    dummies["dummy_2010_2012"] = [1 if 2010 <= y <= 2012 else 0 for y in years]
    dummies["dummy_2020"] = [1 if y == 2020 else 0 for y in years]
    dummies["dummy_2024"] = [1 if y == 2024 else 0 for y in years]
    X_base = imaef_a[["imaef_factor"]].values
    y = pgb_a["pgb_growth"].values
    X1 = np.column_stack([np.ones(len(X_base)), X_base])
    beta1 = np.linalg.lstsq(X1, y, rcond=None)[0]
    ss_res1 = np.sum((y - X1 @ beta1)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2_1 = 1 - ss_res1/ss_tot
    X2 = np.column_stack([X1, dummies.values])
    beta2 = np.linalg.lstsq(X2, y, rcond=None)[0]
    ss_res2 = np.sum((y - X2 @ beta2)**2)
    n, k1, k2 = len(y), 2, X2.shape[1]
    r2_2 = 1 - ss_res2/ss_tot
    bic_1 = n*np.log(ss_res1/n) + k1*np.log(n)
    bic_2 = n*np.log(ss_res2/n) + k2*np.log(n)
    print(f"R² simple: {r2_1:.4f}, R² con dummies: {r2_2:.4f}")
    print(f"BIC simple: {bic_1:.2f}, BIC con dummies: {bic_2:.2f}")
    print(f"Coefs: alpha={beta2[0]:.4f}, beta={beta2[1]:.4f}, d2010_12={beta2[2]:.4f}, d2020={beta2[3]:.4f}, d2024={beta2[4]:.4f}")
    return bic_2 < bic_1, dummies

def eval_recursive(imaef_a, pgb_a, years, weights, use_dummies=False, dummies=None):
    imaef_w = (imaef_a["factor_demanda_interna"].values * weights["demanda_interna"] +
               imaef_a["factor_turismo"].values * weights["turismo"] +
               imaef_a["factor_industria_hidrocarburos"].values * weights["industria_hidrocarburos"])
    y_all = pgb_a["pgb_growth"].values
    results = []
    for t in range(8, len(years) - 1):
        X_tr = imaef_w[:t].reshape(-1, 1)
        y_tr = y_all[:t]
        if use_dummies and dummies is not None:
            X_tr = np.column_stack([X_tr, dummies.iloc[:t].values])
        else:
            X_tr = np.column_stack([np.ones(t), X_tr])
        beta = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
        if use_dummies and dummies is not None:
            X_te = np.array([imaef_w[t]] + dummies.iloc[t].tolist())
        else:
            X_te = np.array([1, imaef_w[t]])
        y_pred = X_te @ beta
        y_act = y_all[t]
        results.append({"year": years[t], "pgb_actual": y_act, "pgb_pred": y_pred, "error": y_act - y_pred, "abs_error": abs(y_act - y_pred)})
    df = pd.DataFrame(results)
    if df.empty:
        return df, {"rmse": np.nan, "mae": np.nan, "dir_acc": np.nan, "rmse_vs_rw": np.nan, "n": 0}
    rmse = np.sqrt(np.mean(df["error"]**2))
    mae = np.mean(df["abs_error"])
    da = np.mean(np.sign(df["pgb_actual"]) == np.sign(df["pgb_pred"])) * 100
    rw_rmse = np.sqrt(np.mean((df["pgb_actual"] - df["pgb_actual"].shift(1))**2))
    return df, {"rmse": rmse, "mae": mae, "dir_acc": da, "rmse_vs_rw": rmse/rw_rmse if rw_rmse > 0 else np.nan, "n": len(df)}

def main():
    print("=" * 70)
    print("FASE A: BRIDGE MEJORADO")
    print("=" * 70)
    imaef, pgb = load_data()
    imaef_a, pgb_a, years = get_annual_data(imaef, pgb)
    print(f"\nDatos: {len(years)} años comunes ({years[0]}-{years[-1]})")
    
    print("\n--- A.2: PESOS ---")
    schemes = compute_weight_schemes(imaef_a, pgb_a)
    
    print("\n--- A.3: QUIEBRES ---")
    use_dummies, dummies = analyze_breaks(imaef_a, pgb_a, years)
    print(f"Usar dummies: {use_dummies}")
    
    print("\n--- A.4: EVALUACIÓN OOS ---")
    all_res = {}
    for name, w in schemes.items():
        df, m = eval_recursive(imaef_a, pgb_a, years, w)
        all_res[name] = {"df": df, "m": m, "w": w}
        print(f"{name}: RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, DirAcc={m['dir_acc']:.1f}%, vsRW={m['rmse_vs_rw']:.4f}")
    
    if use_dummies:
        best = min(all_res, key=lambda x: all_res[x]["m"]["rmse"])
        df_d, m_d = eval_recursive(imaef_a, pgb_a, years, schemes[best], True, dummies)
        all_res[f"{best}_dummies"] = {"df": df_d, "m": m_d, "w": schemes[best]}
        print(f"{best}_dummies: RMSE={m_d['rmse']:.4f}, MAE={m_d['mae']:.4f}, DirAcc={m_d['dir_acc']:.1f}%, vsRW={m_d['rmse_vs_rw']:.4f}")
    
    print(f"\n{'Esquema':<25} {'RMSE':<10} {'MAE':<10} {'DirAcc':<10} {'vsRW':<10}")
    print("-" * 65)
    for n, r in all_res.items():
        print(f"{n:<25} {r['m']['rmse']:<10.4f} {r['m']['mae']:<10.4f} {r['m']['dir_acc']:<10.1f} {r['m']['rmse_vs_rw']:<10.4f}")
    
    best = min(all_res, key=lambda x: all_res[x]["m"]["rmse"])
    print(f"\nMEJOR: {best}")
    print(f"RMSE={all_res[best]['m']['rmse']:.4f}, MAE={all_res[best]['m']['mae']:.4f}, DirAcc={all_res[best]['m']['dir_acc']:.1f}%")
    print("Pesos:", all_res[best]["w"])
    
    # Save
    out = ROOT / "data/analytics/eval_bridge_mejorado.csv"
    pd.concat([r["df"].assign(scheme=n) for n, r in all_res.items()], ignore_index=True).to_csv(out, index=False)
    pd.DataFrame([{"scheme": n, **r["m"]} for n, r in all_res.items()]).to_csv(ROOT / "data/analytics/bridge_mejorado_metrics.csv", index=False)
    print(f"\nSaved to {out}")

if __name__ == "__main__":
    main()
