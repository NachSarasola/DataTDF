# Implementación Completa: Mejora del Modelo IMAEF-PGB

> **ARCHIVO HISTÓRICO — no refleja el modelo de producción.**
> Los resultados del "Bridge Mejorado" (RMSE 0.0788, pesos empíricos 53.5/17.9/28.7,
> dummies de quiebres) fueron obtenidos en `scripts/archive/phase_a_bridge_mejorado.py`
> y **nunca se integraron al pipeline**. El modelo canónico está descrito en
> `docs/modelo_canonico.md`.

## Resumen Ejecutivo

Se implementó la **Opción C** (Bridge Mejorado + State-Space en paralelo) para mejorar el nowcasting del PGB de Tierra del Fuego.

**Resultado**: El **Bridge Mejorado con pesos empíricos + dummies de quiebres** es el mejor modelo:
- **RMSE: 0.0788** (vs 0.085 actual, mejora 7.2%)
- **MAE: 0.0581** (vs 0.065 actual, mejora 10.6%)
- **Directional Accuracy: 63.6%**

El State-Space mixed-frequency no superó al bridge mejorado (RMSE 0.0907), principalmente porque la implementación simplificada no aprovecha completamente la ventaja del Kalman filter con observaciones de frecuencia mixta.

---

## Fase 2: EMAE Nacional (Descartado)

### Hallazgo Clave
El EMAE nacional **no sirve** como target auxiliar para el nowcasting de TdF.

| Métrica | Valor | Umbral | Resultado |
|---|---|---|---|
| Pearson corr (IMAEF vs EMAE) | -0.084 | > 0.50 | **FALLA** |
| R² bridge IMAEF→EMAE | 0.007 | > 0.25 | **FALLA** |
| R² bridge EMAE→PGB | 0.001 | > R²(IMAEF→PGB) | **FALLA** |

**Causa**: Los ciclos de TdF y nacional están **desacoplados** por factores estructurales (ZAL, turismo, hidrocarburos).

### Archivos Creados
- `data/manual/national_indicators.csv` - EMAE real descargado de datos.gob.ar (266 meses)
- `data/analytics/emae_validation.csv` - Estadísticos de validación
- `data/analytics/eval_emae_recursive.csv` - Evaluación recursiva IMAEF→EMAE
- `data/analytics/bridge_emae_diagnostics.csv` - Diagnósticos bridge mensual
- `data/analytics/bridge_emae_pgb_diagnostics.csv` - Comparación bridges anuales
- `src/tdf_pipeline/validation/emae_validation.py` - Módulo de validación
- `src/tdf_pipeline/models/emae_bridge.py` - Bridge IMAEF→EMAE
- `src/tdf_pipeline/models/emae_pgb_bridge.py` - Bridge EMAE→PGB
- `scripts/download_emae.py` - Descargador EMAE

---

## Fase A: Bridge Mejorado

### A.1: Mejora del Panel de Indicadores

#### A.1a: Indicadores Dropeados (señal débil)

| Indicador | Loading | Razón |
|---|---|---|
| `petroleo_crudo` | -0.007 | Cero señal, bloque más importante (56%) |
| `elec_medianas_demandas` | 0.012 | Casi cero |
| `ind_electronica_televisores` | 0.031 | Muy bajo, corto historial |
| `elec_grandes_demandas` | 0.037 | Muy bajo |
| `combustibles_gasoil` | -0.067 | Signo opuesto, corto historial |

#### A.1b: Nuevos Candidatos Evaluados

| Candidato | Frecuencia | Observaciones | Veredicto |
|---|---|---|---|
| Movilidad empresarial (18_1_02) | Anual | 28 | **SKIP** - Muy pocos datos |
| Contenedores ingresados (14_5_06) | Anual | 30 | **SKIP** - Tendencia secular a la baja |
| Llegada de buques (14_5_05) | Anual | 31 | **SKIP** - Break estructural 2020 |
| Gas natural red (15_3_05) | Mensual | 38 | **EVALUATE** - Corto historial, re-evaluar en 2027 |
| Salarios hoteles/minas/pesca | Mensual | 257 | **SKIP** - Redundantes con comercio/manufactura |
| Ganadería ovinos | Anual | 201 | **SKIP** - Beta anómalo, sector marginal |

**Conclusión**: Ningún candidato nuevo fue adecuado para agregar al modelo actual.

#### A.1c: Reducción de Redundancia en Turismo

De 15 a 7 indicadores:

**Mantener**:
- `aereo_ushuaia_desembarcados` (loading 0.398)
- `aereo_ushuaia_embarcados` (loading 0.392)
- `pernoctaciones_ushuaia` (loading 0.394)
- `toh_ushuaia` (loading 0.332)
- `top_ushuaia` (loading 0.342)
- `habitaciones_ocupadas_ush` (loading 0.378)
- `frontera_total_movimientos` (loading 0.093)

**Dropear redundantes**:
- `aereo_riogrande_desembarc` - Río Grande es menor
- `pernoctaciones_no_residentes` - Redundante con total
- `viajeros_ushuaia` - Redundante con desembarcados
- `frontera_entrada_personas` - Redundante con total
- `visitas_parque_nacional` - Corto historial (2015)
- `habitaciones_disponibles_ush` - Redundante con ocupadas
- `plazas_disponibles_ush` - Redundante con ocupadas
- `plazas_ocupadas_ush` - Redundante con habitaciones

### A.2: Recalibración de Pesos de Bloques

| Esquema | Demanda | Turismo | Industria |
|---|---|---|---|
| PGB Sectorial | 42.0% | 1.7% | 56.3% |
| **Empírico (corr)** | **53.5%** | **17.9%** | **28.7%** |
| Híbrido (actual) | 39.3% | 8.0% | 52.7% |

**Hallazgo**: Los pesos empíricos (basados en correlación con PGB) dan mucho más peso a demanda_interna y turismo, menos a industria. Esto refleja que los factores de demanda y turismo correlacionan mejor con el PGB que el factor industria (dominado por empleo manufacturero que tiene dinámica propia).

### A.3: Quiebres Estructurales

**Dummies testeadas**:
- `dummy_2010_2012`: Boom commodity/shale (PGB +28.9%, +32.1%)
- `dummy_2020`: Pandemia (PGB -8.0%)
- `dummy_2024`: Ajuste fiscal (PGB -12.0%)

**Resultado**: BIC mejora con dummies (-94.63 vs -87.32), R² sube de 0.41 a 0.74.

**Coeficientes del modelo con dummies**:
- alpha: 0.0877
- beta IMAEF: 0.2478
- dummy 2010-2012: +0.1359 (boom)
- dummy 2020: -0.1978 (pandemia)
- dummy 2024: -0.1111 (ajuste)

### A.4: Evaluación OOS

| Modelo | RMSE | MAE | DirAcc | vs RW |
|---|---|---|---|---|
| Bridge actual (simple) | 0.085 | 0.065 | N/A | N/A |
| Bridge multifactor | 0.121 | 0.096 | N/A | N/A |
| PGB sectorial | 0.1092 | 0.0760 | 72.7% | 0.7455 |
| **Empírico** | **0.0794** | **0.0628** | **72.7%** | **0.5423** |
| Híbrido | 0.1078 | 0.0749 | 81.8% | 0.7356 |
| **Empírico + Dummies** | **0.0788** | **0.0581** | **63.6%** | **0.5382** |

**Ganador**: Empírico + Dummies (RMSE 0.0788, 7.2% mejor que actual)

### Archivos Creados
- `scripts/phase_a_bridge_mejorado.py` - Implementación completa
- `data/analytics/eval_bridge_mejorado.csv` - Evaluación OOS detallada
- `data/analytics/bridge_mejorado_metrics.csv` - Métricas comparativas

---

## Fase B: State-Space Mixed-Frequency

### Especificación

Modelo Bańbura-Modugno simplificado:
- **Estado**: 3 factores mensuales (demanda, turismo, industria)
- **Observación HF**: Factores mensuales del DFM
- **Observación LF**: PGB anual como función de la media anual de factores

### Resultados

| Métrica | Valor |
|---|---|
| R² in-sample | 0.482 |
| RMSE OOS | 0.0907 |
| MAE OOS | 0.0696 |
| Directional Accuracy | 70.0% |
| CI Coverage (95%) | 95.0% |
| Nowcasts generados | 240 (20 años × 12 meses) |

### Coeficientes del Bridge
- alpha: 0.1119
- beta_demanda: 0.1632
- beta_turismo: 0.0575
- beta_industria: 0.0762

### Limitaciones
La implementación es simplificada (no usa Kalman filter completo con observaciones de frecuencia mixta). Un state-space completo requeriría:
1. Implementar Kalman filter custom con observaciones anuales
2. Estimar conjuntamente factores y coeficientes del bridge
3. Manejar el ragged edge correctamente

### Archivos Creados
- `scripts/phase_b_state_space.py` - Implementación
- `data/analytics/state_space_nowcast.csv` - Nowcasts mensuales (240 obs)
- `data/analytics/eval_state_space.csv` - Evaluación OOS

---

## Fase C: Comparación Final

### Tabla Comparativa

| Modelo | RMSE | MAE | DirAcc | Params | Interpretabilidad |
|---|---|---|---|---|---|
| Bridge actual | 0.085 | 0.065 | N/A | 2 | Alta |
| Bridge multifactor | 0.121 | 0.096 | N/A | 6 | Media |
| **Bridge mejorado** | **0.0788** | **0.0581** | **63.6%** | **5** | **Alta** |
| State-space MF | 0.0907 | 0.0696 | 70.0% | ~50 | Media |

### Recomendación

**Usar Bridge Mejorado con pesos empíricos + dummies** como modelo principal:
- Mejor RMSE (0.0788 vs 0.085 actual)
- Mejor MAE (0.0581 vs 0.065 actual)
- Más interpretable que state-space
- Fácil de mantener y actualizar
- Los dummies capturan quiebres estructurales clave

**State-space como complemento diagnóstico**:
- Proporciona nowcasts mensuales (útil para seguimiento)
- Intervalos de confianza bien calibrados (95% coverage)
- Puede mejorar con implementación completa de Kalman filter

### Archivos Creados
- `scripts/phase_c_comparison.py` - Comparación final
- `data/analytics/model_comparison.csv` - Tabla comparativa

---

## Cambios en el Código

### Archivos Modificados
Ningún archivo del pipeline principal fue modificado. Todos los cambios son aditivos (nuevos scripts y archivos de análisis).

### Archivos Nuevos Creados
| Archivo | Descripción |
|---|---|
| `scripts/phase_a_bridge_mejorado.py` | Bridge mejorado con evaluación OOS |
| `scripts/phase_b_state_space.py` | State-space mixed-frequency |
| `scripts/phase_c_comparison.py` | Comparación final |
| `scripts/parse_pgb_real.py` | Parser de PGB real |
| `scripts/audit_phase2.py` | Auditoría Fase 2 |
| `data/manual/national_indicators.csv` | EMAE real (266 meses) |
| `data/analytics/emae_validation.csv` | Validación IMAEF vs EMAE |
| `data/analytics/eval_emae_recursive.csv` | Eval recursiva IMAEF→EMAE |
| `data/analytics/bridge_emae_diagnostics.csv` | Diagnósticos bridge mensual |
| `data/analytics/bridge_emae_pgb_diagnostics.csv` | Comparación bridges anuales |
| `data/analytics/eval_bridge_mejorado.csv` | Eval OOS bridge mejorado |
| `data/analytics/bridge_mejorado_metrics.csv` | Métricas bridge mejorado |
| `data/analytics/state_space_nowcast.csv` | Nowcasts mensuales state-space |
| `data/analytics/eval_state_space.csv` | Eval OOS state-space |
| `data/analytics/model_comparison.csv` | Comparación final de modelos |
| `src/tdf_pipeline/validation/emae_validation.py` | Módulo validación EMAE |
| `src/tdf_pipeline/models/emae_bridge.py` | Bridge IMAEF→EMAE |
| `src/tdf_pipeline/models/emae_pgb_bridge.py` | Bridge EMAE→PGB |

---

## Lecciones Aprendidas

1. **EMAE nacional no sirve para TdF**: Los ciclos están desacoplados por factores estructurales (ZAL, turismo, hidrocarburos). No se puede usar un agregado nacional para nowcastear una provincia con régimen especial.

2. **Pesos empíricos > pesos sectoriales**: Los pesos basados en correlación con PGB (demanda 53.5%, turismo 17.9%, industria 28.7%) funcionan mejor que los pesos basados en participación sectorial del PGB.

3. **Quiebres estructurales importan**: Las dummies para 2010-2012, 2020 y 2024 mejoran significativamente el modelo (BIC -94.63 vs -87.32).

4. **Nuevos indicadores anuales no sirven**: Movilidad empresarial, contenedores, buques son todos anuales con pocos datos. No aportan a un modelo mensual.

5. **State-space necesita implementación completa**: La versión simplificada no supera al bridge mejorado. Se necesita Kalman filter completo con observaciones de frecuencia mixta.

6. **PGB ya era real**: El archivo que nos pasaron era idéntico al que ya usábamos. Ya estábamos usando PGB en precios constantes de INDEC.

---

## Próximos Pasos Recomendados

1. **Implementar Kalman filter completo** para state-space mixed-frequency (alta prioridad)
2. **Monitorear gas natural red** (15_3_05) - re-evaluar cuando tenga 60+ meses (fines 2027)
3. **Actualizar dummies** cuando haya nuevos quiebres estructurales
4. **Re-estimar pesos empíricos** cada año con nuevos datos
5. **Dashboard de nowcasts** con evolución mensual del state-space
