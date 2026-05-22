# Model Limitations

## Sample Size
- **n=21 total years** (2004-2024), **n=11 with gasto data** (2014-2024).
- With 3 regressors (IMAEF + gasto + EMAE), only ~3.7 observations per parameter.
- Wide confidence intervals; results are **directional, not precise**.

## Deflator Proxy
- Uses Construction sector deflator (2004-2022) + IPC Patagonia (2023-2026) spliced.
- **Not the true PGB deflator for TDF**, but avoids endogeneity of total PGB deflator.
- Construction is a reasonable proxy for public spending costs (materials, labor).

## Fiscal Variable Endogeneity
- **β_gasto drops 80% when controlling for EMAE** (0.29 → 0.06).
- Original β_gasto was likely capturing national economic cycle, not genuine fiscal effect.
- TDF is 48% manufacturing (electronics, plastics, textiles) selling to national market.
- When national activity (EMAE) grows, demand for TDF products grows → spurious fiscal effect.

## EMAE as External Control
- EMAE national is exogenous to TDF (TdF is ~1% of national GDP).
- However, EMAE is **annualized from monthly data** → smoothing may mask volatility.
- β_EMAE ≈ 1.5: consistent with TDF being a manufacturing exporter to national market.

## Structural Breaks
- 2020: COVID lockdowns (IMAEF collapsed, gasto surged).
- 2024: "Motosierra" plan (gasto real -8.9%).
- Model assumes linear relationships across regimes → may not hold.

## IMAEF Factor Model
- 3 factors explain 84% variance of 12 IMAEF sectors.
- Factor interpretation: F1=Internal Demand, F2=Hydrocarbons/Mining, F3=Tourism.
- **Factors are statistical constructs**, not structural economic variables.

## Recursive Evaluation
- Walk-forward evaluation (2010-2024) shows MAE=0.092 for spliced deflator.
- But early years (2010-2013) have no gasto data → evaluation uses IMAEF-only model.
- 2024 error: -9.1% (underpredicted contraction).

## Nowcast Reliability
- 2026 nowcast: -4.32% (based on IMAEF through Feb 2026 + gasto trajectory).
- **Highly uncertain**: depends on IMAEF factor extrapolation and fiscal continuity.
- Should be treated as a **scenario**, not a forecast.

## Recommendations
1. **Use model for direction, not precision**: sign of β matters more than magnitude.
2. **Always compare with and without EMAE**: if β_gasto flips sign, fiscal effect is weak.
3. **Monitor structural breaks**: if regime changes, re-estimate with dummy variables.
4. **Await more gasto data**: n=11 is too small for stable estimates.
5. **Consider sectoral PGB**: aggregate PGB masks heterogeneity (Manufactura 48%, Public 17%, Hydro 7.5%).
