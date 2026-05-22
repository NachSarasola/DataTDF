# Guía de Análisis de Dinámicas Macroeconómicas de Tierra del Fuego

> Para quién: analistas, economistas y tomadores de decisiones que quieren entender las relaciones entre sectores de la economía fueguina.
> Estado del modelo: **versión 6 (rediseño completo)**. DFM mensual-only, 53 indicadores, pesos híbridos, bridge PGB anual.
> Basado en: panel de 53 indicadores, 267 meses (2004-2026), factores extraídos por DFM block-diagonal.

---

## Cómo leer esta guía

Cada sección responde una pregunta específica. Las secciones 1-5 y 9 son **robustas** (se miden entre series/factores del panel, no dependen del target PGB). Las secciones 6-8 y 10 usan el bridge PGB anual y deben interpretarse con cautela dado el tamaño muestral reducido (21 observaciones).

- **Sección 1**: ¿El turismo derrama sobre la demanda interna?
- **Sección 2**: ¿Cómo se conectan los 3 bloques entre sí?
- **Sección 3**: ¿Cuánta memoria tienen los factores?
- **Sección 4**: ¿Qué series predicen a cuáles?
- **Sección 5**: Si un indicador tiene un shock, ¿cómo reaccionan los demás?
- **Sección 6**: ¿Qué series correlacionan más con el PGB anual?
- **Sección 7**: ¿Qué episodios históricos identificó el modelo?
- **Sección 8**: ¿Qué mirar para anticipar la economía?
- **Sección 9**: Patrones estacionales
- **Sección 10**: Limitaciones y auditoría del modelo v6

---

## 1. El efecto derrame del turismo

### Pregunta
Cuando llegan más turistas, ¿se beneficia el resto de la economía?

### Respuesta corta
Sí, pero con un rezago de 5 a 6 meses. El turismo es un **leading indicator** del consumo interno. Esta relación es robusta: se mide entre series del panel, no depende del target PGB.

### Evidencia empírica

**Correlaciones con rezago (factor turismo vs series de demanda interna)**

| Serie               | Correlación máxima | Rezago  | p-value |
| ------------------- | ------------------ | ------- | ------- |
| Salario comercio    | +0.423             | 5 meses | 2e-12   |
| Salario hoteles     | +0.398             | 5 meses | 5e-11   |
| Salario minas       | +0.355             | 5 meses | 6e-9    |
| Supermercado carnes | -0.456             | 6 meses | 2e-13   |
| Supermercado total  | -0.386             | 6 meses | 1e-9    |
| Salario manufactura | -0.424             | 6 meses | 2e-12   |

**Por qué los salarios correlacionan positivo y los supermercados negativo**: el factor turismo tiene estacionalidad marcada (picos en verano). Los salarios suben cuando hay más actividad (correlación positiva con rezago). Los supermercados en cambio caen en verano porque los residentes viajan y compran menos (correlación negativa con rezago). Ambos confirman el mismo fenómeno: el turismo mueve la economía local con 5-6 meses de demora.

**Causalidad de Granger: el turismo predice la demanda interna**

De 15 series de demanda interna testeadas, **13 son Granger-causadas por el factor turismo** (p < 0.05 en al menos un rezago):

| Serie                     | Mejor p-value | Rezagos significativos |
| ------------------------- | ------------- | ---------------------- |
| Supermercado carnes       | 7.5e-22       | 2, 3, 4, 5, 6          |
| Supermercado ventas total | 7.3e-20       | 2, 3, 4, 5, 6          |
| Salario manufactura       | 6.5e-22       | 1, 2, 3, 4, 5, 6       |
| Salario comercio          | 2.9e-9        | 1, 2, 3, 4, 6          |
| Electricidad uso general  | 6.0e-6        | 2, 3, 4, 5, 6          |

**Interpretación económica**: el turismo no es un compartimento aislado. Cuando hay buena temporada, los salarios del sector servicios suben, los comercios facturan más, y la recaudación impositiva aumenta. El efecto se siente con 5-6 meses de rezago.

### Descomposición de varianza

¿Cuánto de la variación de cada serie explica el turismo?

| Serie               | R²    | % varianza explicada |
| ------------------- | ----- | -------------------- |
| Salario comercio    | 0.133 | 13.3%                |
| Salario hoteles     | 0.119 | 11.9%                |
| Salario pesca       | 0.112 | 11.2%                |
| Salario minas       | 0.085 | 8.5%                 |
| Salario manufactura | 0.050 | 5.0%                 |

**Conclusión**: el turismo explica entre 5% y 13% de la varianza de los salarios sectoriales. Este resultado justifica el peso de 8% del bloque turismo en el IMAEF (peso híbrido IIBB).

---

## 2. Interconexión entre los 3 bloques

### Pregunta
¿Los factores de demanda interna, turismo e industria son independientes o se influyen mutuamente?

### Respuesta corta
Los 3 factores son **prácticamente ortogonales en el mismo momento** (correlaciones < 0.07), pero **se Granger-causan entre sí con rezagos**. Es decir: no se mueven juntos hoy, pero lo que pasa en un bloque hoy predice lo que pasará en otro bloque en los próximos meses.

### Correlaciones contemporáneas

| Par                         | Correlación |
| --------------------------- | ----------- |
| Demanda interna ↔ Turismo   | -0.038      |
| Demanda interna ↔ Industria | +0.029      |
| Turismo ↔ Industria         | -0.065      |

Todas cercanas a cero. Esto valida la estructura block-diagonal del modelo.

### Causalidad de Granger entre factores

**34 de 36 relaciones son significativas** (p < 0.05 en al menos un rezago). Las direcciones más importantes:

#### Industria → Demanda interna (6 de 6 rezagos significativos)
F-stat rezago 1: 53.64, p < 1e-11. La actividad industrial es el predictor más fuerte de la demanda interna.

#### Industria → Turismo (6 de 6 rezagos significativos)
F-stat rezago 5-6: >12, p < 1e-12. La industria predice el turismo con rezagos de 5-6 meses.

#### Turismo → Demanda interna (5 de 6 rezagos significativos)
F-stat rezago 6: 24.59, p < 1e-22. El efecto derrame del turismo tarda en manifestarse.

### Mapa de interconexión

```
Industria ──────→ Demanda interna
    │                   │
    │                   │
    ↓                   ↓
Turismo ←───────────────┘
```

**Conclusión**: los 3 bloques forman un **sistema interconectado**. Un shock en cualquiera de ellos se transmite a los otros con rezagos de 1 a 6 meses.

---

## 3. Autocorrelación de los factores (PACF)

### Pregunta
¿Cuánta "memoria" tiene cada factor?

### Resultados

**Factor Demanda Interna**: fuerte estacionalidad anual (rezago 12 = +0.663) y ciclo semestral (rezago 11 = -0.614). Memoria de hasta 12 meses.

**Factor Turismo**: estacionalidad anual muy marcada (rezago 12 = +0.583). Altamente predecible por su patrón estacional: verano alto, invierno bajo, con picos en julio.

**Factor Industria**: menos persistente. Solo 4 rezagos significativos de 12. Responde más a shocks externos (tipo de cambio, políticas de promoción) que a patrones estacionales. Pero sí tiene estacionalidad anual (rezago 12 = +0.423).

### Implicancia
- **Demanda y turismo**: se pueden predecir con modelos estacionales (SARIMA).
- **Industria**: es más difícil de predecir porque depende de factores exógenos. El DFM la captura mejor que un modelo univariado.

---

## 4. Granger Scan: qué series predicen a cuáles

### Top relaciones más significativas

| Target | Predictor | Mejor p-value |
|---|---|---|
| Frontera total movimientos | Frontera entradas | 3.0e-44 |
| Frontera total movimientos | Frontera salidas | 4.9e-41 |
| Frontera total movimientos | Supermercado carnes | 1.3e-22 |
| Supermercado almacén | Supermercado carnes | 6.6e-13 |
| Frontera salidas | Supermercado carnes | 3.2e-9 |

### Patrones identificados

1. **Las series de frontera se predicen entre sí** (p < 1e-40): esperable porque entradas + salidas = total.
2. **La frontera predice los supermercados** (p < 1e-10): los movimientos en el paso San Sebastián anticipan las ventas.
3. **Los indicadores de flujo predicen los de resultado**: primero llega la gente, luego consume.

---

## 5. VAR: Respuesta al impulso (IRF)

### Hallazgos clave

**Shock en frontera (entradas de personas)**:
- Los supermercados responden positivamente en los horizontes 1-3 meses.
- El efecto se disipa después del horizonte 4.

**Shock en supermercado (ventas totales)**:
- La frontera responde positivamente en los horizontes 1-2 meses.
- Efecto bidireccional: más turistas → más ventas, pero también más ventas → más turismo.

### Limitación del IRF
El VAR se estimó con series en niveles. Lo que importa es la **dirección** y el **horizonte** del efecto.

---

## 6. Indicadores coincidentes: qué series mejor reflejan el PGB anual

### Contexto importante
Las correlaciones que siguen son contra el **PGB anual oficial** (dataset 13_1_09, 21 observaciones). Con muestras tan chicas, las correlaciones individuales deben interpretarse con cautela. El DFM es más robusto porque usa múltiples series simultáneamente.

### Top series por correlación con el crecimiento del PGB anual

| Serie                          | Correlación | Observaciones | Qué es                                     |
| ------------------------------ | ----------- | ------------- | ------------------------------------------ |
| Empleo industria manufacturera | Alta        | ~20           | Puestos en manufactura (trimestral, ffill) |
| Supermercado electrónicos      | Moderada    | ~26           | Ventas de electrónicos                     |
| Frontera entradas              | Moderada    | ~24           | Movimientos fronterizos                    |
| Aéreo Ushuaia desembarcados    | Moderada    | ~24           | Pasajeros aéreos                           |

### Patrón
Las series con mayor correlación son las de **empleo industrial** y **supermercados electrónicos**. El consumo de energía y los movimientos fronterizos también correlacionan significativamente.

### Advertencia
Con solo 21 observaciones anuales, las correlaciones individuales pueden ser espurias. El bridge IMAEF (R²=20.3%) es más robusto porque sintetiza 53 indicadores en un solo índice.

---

## 7. Episodios históricos identificados por el modelo

### COVID-19 (marzo-abril 2020)

- **Factor turismo**: caída significativa (el peor valor de toda la serie).
- **Factor industria**: caída notable.
- **IMAEF level**: cayó de ~100 a ~93 (caída del 7%).
- **Recuperación**: el factor industria se recuperó desde octubre 2020; el turismo tardó hasta 2021.

### Devaluación 2023-2024

- **IIBB nominal** subió fuertemente, pero las series reales de consumo cayeron.
- **Factor demanda interna** se mantuvo relativamente estable (la deflación por IPC corrigió el sesgo).
- **Factor industria** mostró mayor volatilidad.

### Recesión 2024-2026

- **Factor industria**: tendencia descendente sostenida, con valores de -3.43 desvíos en su punto más bajo.
- **IMAEF level**: cayó de ~102.8 a ~87.2 (caída del 15%).
- **Nowcast 2026**: -18.4% (IC: -55% a +19%), sugiere contracción pero con alta incertidumbre.

---

## 8. Qué mirar para anticipar la economía

### Leading indicators (señales tempranas)

Basado en correlaciones con rezago y causalidades de Granger del panel v6:

| Indicador                         | Qué anticipa         | Rezago    | Fuerza                 |
| --------------------------------- | -------------------- | --------- | ---------------------- |
| **Factor industria**              | Demanda interna      | 1 mes     | Muy fuerte (p < 1e-11) |
| **Factor industria**              | Turismo              | 5-6 meses | Fuerte (p < 1e-12)     |
| **Factor turismo**                | Demanda interna      | 5-6 meses | Fuerte (p < 1e-10)     |
| **Pasajeros aéreos Ushuaia**      | Ventas supermercados | 3-6 meses | Moderada (p < 1e-8)    |
| **Frontera San Sebastián**        | Salarios comercio    | 4-6 meses | Moderada (p < 1e-8)    |
| **Electricidad grandes demandas** | Recaudación IIBB     | 2-3 meses | Moderada (p < 1e-6)    |
| **Tasa de desocupación**          | Demanda interna      | 2-4 meses | Nuevo indicador v6     |
| **Empleo registrado total**       | Consumo interno      | 1-3 meses | Nuevo indicador v6     |

### Cómo usar esta info

1. **Si sube la industria hoy** → esperá que suba la demanda interna el próximo mes y el turismo en 5-6 meses.
2. **Si sube el turismo hoy** → esperá que suban los salarios y supermercados en 5-6 meses.
3. **Si suben los pasajeros aéreos** → esperá que suban las ventas de supermercados en 3-6 meses.
4. **Si cae la electricidad industrial** → esperá que caiga la recaudación en 2-3 meses.
5. **Si sube la tasa de desocupación** → esperá que caiga la demanda interna en 2-4 meses.
6. **Si cae el empleo registrado** → esperá que caiga el consumo en 1-3 meses.

---

## 9. Patrones estacionales

### Turismo

| Mes     | Tendencia                                    |
| ------- | -------------------------------------------- |
| Dic-Mar | **Pico** (verano austral)                    |
| Jul     | **Pico secundario** (vacaciones de invierno) |
| Abr-May | **Valle**                                    |
| Ago-Nov | **Valle**                                    |

**Amplitud**: el factor turismo oscila entre -2.2 y +3.2 desvíos estándar.

### Demanda interna

| Mes     | Tendencia                             |
| ------- | ------------------------------------- |
| Dic     | **Pico** (aguinaldo, fin de año)      |
| Mar     | **Pico secundario** (vuelta a clases) |
| Ene-Feb | **Valle** (vacaciones)                |
| Jul     | **Valle**                             |

**Amplitud**: oscila entre -2.7 y +2.4 desvíos estándar.

### Industria

| Patrón              | Descripción                                           |
| ------------------- | ----------------------------------------------------- |
| Poca estacionalidad | Responde más a shocks externos                        |
| Volatilidad         | Desvío 1.168 (vs 0.985 de turismo y 1.085 de demanda) |
| Picos en rezago 12  | Estacionalidad anual débil (PACF = +0.423)            |

---

## 10. Limitaciones y auditoría del modelo v6

### Estado actual del modelo
Esta guía describe el modelo **versión 6 (rediseño completo)**. Una auditoría exhaustiva identificó tres fallas estructurales en versiones anteriores que motivaron este rediseño:

### Fallas estructurales corregidas

**1. No existía un PGB trimestral oficial**
- IPIEC publica el PGB (dataset 13_1_09) sólo **anual**: 2004-2024, 21 observaciones.
- El "target trimestral" usado en versiones anteriores era una desagregación interna sin variación intra-anual genuina.
- **Corrección**: el IMAEF pasa a ser un índice mensual coincidente; el nowcast se reformula como nowcast del PGB anual.

**2. El panel desaprovechaba el banco de datos**
- Se usaban ~13 de 99 datasets IPIEC disponibles.
- **Corrección**: panel ampliado a 53 indicadores incorporando empleo registrado (03_1_14), tasas laborales (03_2_06), hidrocarburos (14_2_01), comercio exterior (13_3_01, 13_3_05), banca (14_7_01/02), y ganadería (14_1_05).

**3. Cobertura truncada y ponderación circular**
- Construcción se ingería desde 2021 (disponible desde 2000); parque nacional desde 2023 (disponible desde 2015).
- Los pesos Ridge del IMAEF eran circulares (R²=1.0 falso; recalculado sin circularidad da R²=1.7%).
- La varianza explicada de "77.5%" tenía un bug en el denominador (real: 41.4%).
- **Corrección**: pesos híbridos IIBB+PGB sectorial; extensión de coberturas; corrección de fórmulas.

### Limitaciones que persisten

**Muestra pequeña del PGB anual**
- 21 observaciones anuales (2004-2024).
- Los intervalos de confianza del nowcast son muy amplios (±37pp para 2026).
- La evaluación LOYO tiene solo 20 predicciones.

**Causalidad de Granger ≠ causalidad real**
- Granger-causalidad significa "ayuda a predecir", no "causa en el sentido físico".

**Cambios estructurales**
- El COVID cambió las relaciones entre variables.
- 10 de 53 indicadores muestran cambios estructurales (pre vs post COVID).

**IPC 2014-2016**
- La deflación de ese período es imperfecta (subestima inflación por 10-20pp).

**Pesos híbridos**
- Los pesos (industria 53%, demanda 39%, turismo 8%) son una solución pragmática pero no perfecta. El turismo captura el derrame de forma aproximada; la asignación exacta requeriría una Cuenta Satélite de Turismo completa.

### Qué es válido en esta guía

| Sección                     | Estado               | Motivo                                                      |
| --------------------------- | -------------------- | ----------------------------------------------------------- |
| 1. Efecto derrame turismo   | **Válido**           | Correlaciones y Granger entre series del panel              |
| 2. Interconexión bloques    | **Válido**           | Granger entre factores, no depende del target               |
| 3. PACF de factores         | **Válido**           | Propiedad intrínseca de los factores                        |
| 4. Granger Scan             | **Válido**           | Correlaciones entre series del panel                        |
| 5. VAR IRF                  | **Válido (parcial)** | Dirección/horizonte ok; magnitudes cambiarán                |
| 6. Indicadores coincidentes | **Exploratorio**     | Solo 21 obs anuales; correlaciones individuales con cautela |
| 7. Episodios históricos     | **Válido**           | Los factores capturan shocks reales                         |
| 8. Leading indicators       | **Válido**           | Basado en Granger del panel v6                              |
| 9. Patrones estacionales    | **Válido**           | PACF de factores, no depende del target                     |

---

## Apéndice: archivos de datos

Todos los resultados están en `data/analytics/`:

| Archivo                      | Contenido                                |
| ---------------------------- | ---------------------------------------- |
| `imaef_monthly.parquet`      | IMAEF + 3 factores mensuales (267 meses) |
| `target_pgb_annual.parquet`  | PGB anual oficial (21 obs)               |
| `indicators_m.parquet`       | 53 indicadores mensuales                 |
| `dfm_loadings.csv`           | Cargas factoriales (53 params)           |
| `bridge_pgb_diagnostics.csv` | Diagnósticos del bridge PGB              |
| `pgb_annual_nowcast.csv`     | Nowcast PGB 2026                         |
| `eval_loyo_detail.csv`       | Evaluación LOYO año por año              |
| `eval_table_annual.csv`      | Resumen: RW vs Media vs Bridge           |
| `weight_validation.csv`      | 5 fuentes de pesos                       |
| `factor_selection.csv`       | Bai-Ng criteria                          |
| `block_validation.csv`       | Asignación de bloques                    |
| `indicator_quality.csv`      | R² por indicador                         |
| `stationarity_tests.csv`     | ADF tests                                |
| `tourism_correlations.csv`   | Correlaciones turismo ↔ demanda          |
| `tourism_granger.csv`        | Tests de Granger turismo → demanda       |
| `cross_factor_analysis.csv`  | Correlaciones y Granger entre factores   |
| `factor_pacf.csv`            | Autocorrelación parcial de los factores  |
| `ipc_deflator.parquet`       | Deflactor IPC empalmado (268 meses)      |
