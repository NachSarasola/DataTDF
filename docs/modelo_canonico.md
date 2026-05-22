# Modelo Canónico IMAEF — Descripción técnica

> Este documento describe el modelo **que efectivamente corre** en producción.
> Cada coeficiente y métrica citada es reproducible ejecutando:
> `python scripts/run_monthly_cycle.py`

---

## Arquitectura

```
Indicadores mensuales IPIEC (~40 series)
   │ (transformados en build_modeling_dataset.py: log-diff/yoy/nivel según tcode)
   ▼
DFM mensual de bloques (dfm_mixed_freq.py)
   │  k=3 factores: demanda_interna | turismo | industria_hidrocarburos
   │  SUPUESTO DE DISEÑO — no hallazgo empírico. Justificación: estructura
   │  económica de TDF. Bai-Ng se reporta en factor_selection.csv como contraste.
   │  Estimación: DynamicFactorMQ (EM / máx. verosimilitud), AR(1) por factor.
   ▼
Factores mensuales → IMAEF mensual (imaef_monthly.parquet)
   │  Pesos: HÍBRIDOS — turismo desde IIBB (8%), industria desde PGB sectorial,
   │  demanda interna = 100% - turismo - industria.
   │  Base: 2004-01-01 a 2010-12-31.
   │
   ├──► IMAEF TRIMESTRAL (media de 3 meses)
   │       │
   │       ▼
   │    Bridge trimestral (bridge_quarterly_diagnostics.csv)
   │    pgb_growth_q ~ α + β·imaef_q + d_2020Q2 + d_2024Q1
   │    OLS, SE robustos HAC (Newey-West, maxlags=4), t-distribución
   │    n ≈ 80 observaciones trimestrales
   │    Target: VABk (constantes 2004) de modelo de cierre
   │       │
   │       ▼
   │    Nowcast trimestral → vab_nowcast.parquet
   │    (cargado por dashboard.py como "Nowcast VAB Trimestral")
   │
   └──► IMAEF ANUAL (media de 12 meses)
           │
           ▼
        Bridge anual SIMPLE (bridge_pgb_diagnostics.csv)
        pgb_growth_annual ~ α + β·imaef_annual
        sklearn OLS, n ≈ 21 — ANCLA DE RECONCILIACIÓN ÚNICAMENTE
           │
        Bridge anual MULTIFACTOR RIDGE (bridge_pgb_multifactor_diagnostics.csv)
        pgb_growth_annual ~ Ridge(F1,F2,F3,F1_lag1,F2_lag1,F3_lag1), α=0.1
        n ≈ 21, usado para nowcast anual en pgb_annual_nowcast.csv
```

---

## Orquestador único

```
python scripts/run_monthly_cycle.py
```

Pasos en orden:
1. Ingestión + extracción + armonización + QA (`run_monthly_pipeline`)
2. PGB anual y pesos sectoriales (`extract_pgb_sectoral`)
3. Dataset de modelado: indicadores transformados, target_vabk_q (`build_modeling_dataset`)
4. Bai-Ng IC/PC para k=1..10 → `factor_selection.csv` (diagnóstico, no override)
5. DFM → IMAEF + bridge anual + **bridge trimestral** → `vab_nowcast.parquet`
6. Block validation → `block_validation.csv` (tasa de reasignación)
7. Evaluación pseudo-tiempo-real (expanding window)
8. Spillover de turismo → demanda interna
9. Validación integral del modelo
10. Descomposición de sorpresas (news)
11. Boletín + dashboard + notebook científico

---

## Outputs clave

| Archivo | Descripción |
|---|---|
| `imaef_monthly.parquet` | IMAEF mensual (nivel e índices YoY/MoM) |
| `vab_nowcast.parquet` | Nowcast trimestral con IC al 90% — **entregable principal** |
| `bridge_quarterly_diagnostics.csv` | β, SE HAC, t, p-value, R², R²adj del bridge trimestral |
| `bridge_pgb_diagnostics.csv` | Bridge anual simple (reconciliación) |
| `pgb_annual_nowcast.csv` | Nowcast anual Ridge (reconciliación) |
| `factor_selection.csv` | Bai-Ng IC/PC para k=1..10 |
| `block_validation.csv` | Correlación de cada indicador con su factor asignado |
| `dfm_loadings.csv` | Loadings de todos los indicadores en el DFM |
| `imaef_block_weights.csv` | Pesos comparados: híbrido, sectorial, empírico, Ridge, IIBB |

---

## Supuestos documentados

### k=3 factores
Supuesto de diseño basado en la estructura económica de TDF:
- `demanda_interna`: consumo privado, supermercados, crédito, construcción
- `turismo`: pernoctaciones, aéreo, hotelería, frontera
- `industria_hidrocarburos`: manufactura ZAL, gas, petróleo, electricidad industrial

El Bai-Ng en `factor_selection.csv` puede recomendar un k diferente. Si IC_p1
minimiza en k≠3, documentarlo; la identidad estructural de los factores justifica
mantener k=3, pero el desvío debe reportarse explícitamente.

### Pesos de bloque: híbridos
- Turismo: 8% (IIBB) — captura spillover a comercio/transporte/servicios
- Industria: desde VAB sectorial (13_1_11) — captura la producción real, no el VBP bruto
- Demanda interna: complemento

El IMAEF es sensible a esta elección. `imaef_block_weights.csv` compara 5 esquemas.
El criterio definitivo para elegir pesos es RMSE OOS del bridge trimestral
(pendiente de implementar en Fase 4).

### Dummies de shock en el bridge trimestral
- `d_2020Q2`: contracción COVID (pulso)
- `d_2024Q1`: ajuste fiscal 2024 (pulso)

Estas dummies manejan residuos outlier **en el bridge**, sin modificar el IMAEF.
El índice muestra las contracciones reales; el bridge las aísla para no inflar σε.
En evaluación recursiva, activar solo en folds posteriores al shock.

### VABk trimestral como target
El VABk trimestral es una desagregación modelística del modelo de cierre provincial,
no un dato observado. Los IC del nowcast incorporan la incertidumbre de la regresión
OLS pero NO la incertidumbre adicional de la desagregación. Documentar en informes.

---

## Inferencia disponible

El bridge trimestral (`fit_bridge_pgb_quarterly`) produce:

- `beta_imaef`: coeficiente OLS de IMAEF sobre crecimiento VABk trimestral
- `se_beta_hac`: error estándar Newey-West (maxlags=4)
- `t_beta`: estadístico t
- `p_beta`: p-value bilateral (H₀: β=0)
- `r_squared_adj`: R² ajustado
- `residual_std`: σε con corrección de df (sqrt(SSR/(n-2)))

Si `p_beta > 0.05`, el IMAEF **no** predice significativamente el VABk trimestral
a frecuencia estándar. Ese también es un resultado honesto que debe publicarse.

---

## Lo que NO hace este modelo

- No incluye el VABk en el estado latente del DFM (se eliminó en v3 para evitar circularidad)
- No selecciona predictores automáticamente (los bloques son de diseño)
- No ajusta el IMAEF por quiebres (muestra contracciones reales)
- No reconcilia formalmente los nowcasts trimestrales con el PGB anual (ancla visual únicamente)
- No produce IC que incorporen la incertidumbre del modelo de cierre provincial
