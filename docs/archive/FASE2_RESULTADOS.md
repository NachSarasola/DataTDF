Goal
- Improve the IMAEF-PGB nowcasting model for Tierra del Fuego via parallel implementation of Bridge Mejorado and State-Space Mixed-Frequency (Option C), achieving lower OOS RMSE while maintaining parsimony.
Constraints & Preferences
- Target TdF only; ignore other provinces.
- Prefer parsimonious, interpretable models over complex overfitted ones.
- Maintain rigorous out-of-sample recursive evaluation.
- Use empirical evidence for weights and structural breaks over theoretical assumptions.
Progress
Done
- Phase 2 (EMAE): Downloaded real EMAE from datos.gob.ar (266 months). Validated vs IMAEF: Pearson corr -0.084, cycles decoupled. EMAE discarded as auxiliary target.
- Phase A (Bridge Mejorado): Dropped 5 weak indicators (petroleo_crudo, elec_medianas_demandas, ind_electronica_televisores, elec_grandes_demandas, combustibles_gasoil). Evaluated 4 weight schemes: empirical weights (Demanda 53.5%, Turismo 17.9%, Industria 28.7%) outperformed sectorial and hybrid.
- Added structural break dummies (2010_2012, 2020, 2024). BIC improved -87.32 → -94.63. R² increased 0.41 → 0.74.
- Best model: Empirical weights + dummies. RMSE 0.0788 (-7.2% vs baseline 0.085), MAE 0.0581 (-10.6%), DirAcc 63.6%.
- Phase B (State-Space MF): Implemented simplified Bańbura-Modugno. RMSE 0.0907, MAE 0.0696, DirAcc 70.0%, CI coverage 95.0%. Did not beat bridge.
- Phase C (Comparison): Final comparison table generated. Bridge Mejorado selected as primary model.
- Verified PGB target: User-provided CSV identical to existing target_pgb_annual.parquet (already constant prices).
- Evaluated new indicators: movilidad_empresarial, contenedores, llegada_buques (annual, low obs) → skipped. gas_natural_red, salarios dropeados → skipped.
- Generated docs/IMPLEMENTACION_COMPLETA.md with full results and 20 output files verified.
In Progress
- None (implementation and documentation complete).
Blocked
- State-Space implementation is simplified; full Kalman filter with mixed-frequency observations needed to potentially beat bridge.
Key Decisions
- EMAE nacional discarded: Cycles decoupled from TdF due to ZAL, tourism, and hydrocarbon dynamics.
- Empirical weights adopted: Correlation-based weights outperform sectorial PGB shares in OOS prediction.
- Structural break dummies included: Significant BIC improvement; captures 2010-12 boom, 2020 pandemic, 2024 fiscal shock.
- Bridge Mejorado selected as primary: Simpler, more interpretable, better OOS RMSE than State-Space.
- New annual indicators rejected: Insufficient observations for monthly model integration.
Next Steps
- Implement full Kalman filter for State-Space mixed-frequency (high priority for monthly nowcasts).
- Monitor gas_natural_red (15_3_05) for future inclusion when history >60 months (~2027).
- Update dummies and re-estimate empirical weights annually with new data.
- Build monthly nowcast dashboard using State-Space outputs (state_space_nowcast.csv).
- Integrate Bridge Mejorado weights and dummies into main pipeline (src/tdf_pipeline/models/bridge.py).
Critical Context
- Best model RMSE: 0.0788 (vs 0.085 baseline, 7.2% improvement).
- Empirical weights: Demanda 53.5%, Turismo 17.9%, Industria 28.7%.
- Dummies: 2010-12 (+0.136), 2020 (-0.198), 2024 (-0.111). Bridge coefs: alpha=0.0877, beta=0.2478.
- EMAE correlation with IMAEF: -0.084 (p=0.175). Rolling corr mean -0.22.
- State-Space: 240 monthly nowcasts generated. CI coverage 95.0%.
- PGB target already in constant prices; no deflation needed.
- 2024 PGB error (-0.076) partially captured by dummy_2024 coefficient (-0.111).
Relevant Files
- scripts/phase_a_bridge_mejorado.py: Bridge improvement implementation and OOS evaluation.
- scripts/phase_b_state_space.py: State-space mixed-frequency model implementation.
- scripts/phase_c_comparison.py: Final model comparison script.
- data/analytics/eval_bridge_mejorado.csv: OOS evaluation results for all weight schemes.
- data/analytics/model_comparison.csv: Final comparison table of all models.
- data/analytics/state_space_nowcast.csv: 240 monthly nowcasts with confidence intervals.
- docs/IMPLEMENTACION_COMPLETA.md: Complete implementation report and audit.
- data/manual/national_indicators.csv: Real EMAE data (266 months, downloaded from datos.gob.ar).
- src/tdf_pipeline/models/emae_bridge.py: IMAEF→EMAE bridge module.
- src/tdf_pipeline/validation/emae_validation.py: EMAE validation module.

## 1. Descubrimientos Clave

### 1.1 EMAE Real Descargado

- **Fuente**: datos.gob.ar (dataset oficial del INDEC)
- **URL**: https://www.datos.gob.ar/dataset/sspm-estimador-mensual-actividad-economica-emae-apertura-sectorial-base-2004
- **Datos**: 266 meses (2004-01 a 2026-02), 16 sectores
- **Problema**: No incluye columna "EMAE total"; se computó como promedio simple de sectores (proxy)
- **Archivo**: `data/manual/national_indicators.csv`

### 1.2 Validación IMAEF vs EMAE

| Métrica | Valor | Umbral | Resultado |
|---|---|---|---|
| Pearson corr | -0.084 | > 0.50 | **FALLA** |
| Spearman corr | -0.115 | > 0.50 | **FALLA** |
| Rolling mean corr | -0.222 | > 0.30 | **FALLA** |
| % alta corr (>0.6) | 0.0% | > 20% | **FALLA** |
| % baja corr (<0.3) | 89.1% | < 50% | **FALLA** |
| Granger IMAEF→EMAE | Significativo | - | Parcial |
| Granger EMAE→IMAEF | No significativo | - | - |

**Interpretación**: IMAEF y EMAE tienen ciclos **desacoplados**. La correlación negativa (-0.08) sugiere que cuando la economía nacional crece, TdF a veces contrae (y viceversa).

### 1.3 Bridge IMAEF → EMAE (Mensual)

| Métrica | Valor | Interpretación |
|---|---|---|
| R² (in-sample) | 0.007 | Cero poder explicativo |
| Beta | -0.364 (p=0.175) | No significativo |
| RMSE (OOS) | 0.046 | - |
| Directional Accuracy | 50.2% | Igual que moneda |
| RMSE vs Random Walk | 0.747 | Mejor que RW, pero sin dirección |

**Conclusión**: El bridge no tiene poder predictivo. El IMAEF no predice el EMAE.

### 1.4 Bridge EMAE → PGB (Anual)

| Métrica | EMAE→PGB | IMAEF→PGB |
|---|---|---|
| R² | 0.001 | 0.004 |
| Beta | 0.025 (p=0.88) | -0.035 (p=0.80) |
| N obs | 20 | 20 |

**Conclusión**: EMAE es **peor** predictor que IMAEF para PGB. Ambos tienen R² cercano a cero.

---

## 2. Por Qué Falló el Enfoque EMAE

### 2.1 Desacople Estructural

Tierra del Fuego tiene un ciclo económico propio impulsado por:

1. **Régimen ZAL** (Zona Libre de Allá): Las importaciones/exportaciones no siguen el ciclo nacional
2. **Turismo**: Estacionalidad y demanda internacional, no nacional
3. **Hidrocarburos**: Precios internacionales del petróleo, no ciclo doméstico
4. **Gasto público provincial**: Decisiones locales, no federales

### 2.2 Evidencia Empírica

- Correlación negativa (-0.08) entre IMAEF y EMAE
- 89% del tiempo la correlación rolling es < 0.3
- El bridge IMAEF→EMAE tiene R² = 0.007 (prácticamente cero)
- Granger causality solo va IMAEF→EMAE (unidireccional, débil)

### 2.3 Implicancia

El EMAE no puede usarse como:
- Target auxiliar para multiplicar la muestra
- Variable de validación del IMAEF
- Puente entre IMAEF y PGB

---

## 3. Archivos Creados en Fase 2

| Archivo | Descripción | Tamaño |
|---|---|---|
| `data/manual/national_indicators.csv` | EMAE real (266 meses) | 8.9 KB |
| `data/analytics/emae_validation.csv` | Estadísticos de validación | 493 B |
| `data/analytics/eval_emae_recursive.csv` | Evaluación recursiva IMAEF→EMAE | 29.3 KB |
| `data/analytics/bridge_emae_diagnostics.csv` | Diagnósticos bridge mensual | 285 B |
| `data/analytics/bridge_emae_pgb_diagnostics.csv` | Comparación bridges anuales | 486 B |
| `src/tdf_pipeline/validation/emae_validation.py` | Módulo de validación | 13.6 KB |
| `src/tdf_pipeline/models/emae_bridge.py` | Bridge IMAEF→EMAE | 10.8 KB |
| `src/tdf_pipeline/models/emae_pgb_bridge.py` | Bridge EMAE→PGB | 9.7 KB |
| `scripts/download_emae.py` | Descargador EMAE | 3.9 KB |

---

## 4. Estado del Modelo Principal

### 4.1 Bridge IMAEF → PGB (Actual)

- **R²**: 0.408 (20 obs, 2 parámetros)
- **Beta**: significativo
- **RMSE OOS**: ~0.10 (alto)
- **Errores clave**: 2021 (+0.118), 2024 (-0.076)

### 4.2 Problema Estructural

El cuello de botella son las **21 observaciones anuales** del PGB. Ningún bridge simple puede superar esta limitación sin:
1. Más datos anuales (imposible)
2. Datos mensuales del target (no existen)
3. State-space mixed-frequency (Fase 4)

---

## 5. Análisis: PGB a Precios Corrientes vs Constantes

### 5.1 Situación Actual

El PGB actual está en **valores constantes** (precios de un año base). Esto requiere:
- Deflactar series nominales con IPC
- Empalmar deflactores (13_1_15 + IPC)
- Ajustar por cambios de base

### 5.2 Propuesta: Usar PGB a Precios Corrientes

**Ventajas**:
1. **Sin deflación**: Las series del IPIEC ya están en precios corrientes
2. **Sin empalme**: No hay que splicear deflactores
3. **Menos ruido**: La deflación introduce errores de medición
4. **Datos directos**: El IPIEC publica PGB en precios corrientes

**Desventajas**:
1. **Inflación incluida**: El PGB nominal mezcla crecimiento real + inflación
2. **Interpretación**: El nowcast sería de PGB nominal, no real
3. **Comparabilidad**: No se puede comparar directamente con informes oficiales (que usan reales)

### 5.3 Evaluación Conceptual

El bridge IMAEF → PGB actual usa:
- **IMAEF**: Construido con indicadores en **volumen** (desestacionalizados, sin inflación)
- **PGB**: En **valores constantes** (sin inflación)

Si cambiamos a PGB nominal:
- **IMAEF**: Sigue en volumen
- **PGB**: Incluye inflación

**Problema**: El IMAEF mide actividad real, pero el PGB nominal incluye precios. La relación sería:

```
PGB_nominal = Actividad_real × Nivel_precios
```

Si el IMAEF mide Actividad_real, el bridge capturaría solo la parte real. La parte de precios sería ruido.

### 5.4 Alternativa: Bridge en Dos Etapas

1. **Bridge 1**: IMAEF → PGB_real (como ahora)
2. **Bridge 2**: IPC → deflactor PGB
3. **PGB_nominal** = PGB_real × deflactor

Esto es más limpio que usar PGB nominal directamente.

### 5.5 Recomendación

**NO cambiar a PGB nominal** como target principal porque:
1. El IMAEF mide actividad real, no nominal
2. La inflación argentina es un shock exógeno que el IMAEF no captura
3. El nowcast de PGB real es más útil para política económica
4. La deflación ya está hecha (el pipeline usa valores constantes)

**SÍ explorar** PGB nominal como:
- Variable de validación cruzada
- Diagnóstico de si el error viene de la deflación
- Input para el state-space mixed-frequency

---

## 6. Próximos Pasos

### 6.1 Fase 3 (Prioridad Alta)
- Extraer 13_1_15 (deflactor implícito PGB)
- Splicear con IPC para 2023-2024
- Re-deflactar gasto público correctamente
- Re-evaluar bridge fiscal

### 6.2 Fase 4 (Prioridad Alta)
- Implementar Bańbura-Modugno state-space
- PGB anual como observable de baja frecuencia
- IMAEF mensual como indicador coincidente
- Nowcast mixed-frequency

### 6.3 Fase 5 (Prioridad Media)
- Pesca mensual (14_1_10/11)
- Movilidad empresarial (18_1_02)
- CST turismo (16_4_xx)

### 6.4 Fase 6 (Prioridad Baja)
- Dashboard fiscal para explicar error 2024
- Página web con evolución de gasto

---

## 7. Conclusión General de Fase 2

El EMAE nacional **no sirve** como target auxiliar para el nowcasting de TdF. Los ciclos están desacoplados por factores estructurales (ZAL, turismo, hidrocarburos).

**Lección aprendida**: No se puede usar un agregado nacional para nowcastear una provincia con régimen especial.

**Camino forward**:
1. Mejorar el bridge simple IMAEF → PGB (Fase 3: deflación correcta)
2. Ir al state-space mixed-frequency (Fase 4)
3. Agregar predictores locales (Fase 5)

El problema de las 21 observaciones sigue siendo el cuello de botella principal. Solo el state-space mixed-frequency puede resolverlo sin datos adicionales.
