# Guía de Análisis de Dinámicas Macroeconómicas de Tierra del Fuego

> Para quién: analistas, economistas y tomadores de decisiones que quieren entender las relaciones entre sectores de la economía fueguina.
> Estado del modelo: **versión 7**. DFM mensual, 58 indicadores, pesos híbridos, bridge PGB anual con CI correcto.
> Basado en: panel de 58 indicadores, 268 meses (2004-2026), factores extraídos por DFM block-diagonal.
> Correcciones v7 respecto a v6: deflactor IPC privado 2007-2016, STL estacional, series bancarias trimestrales nativas, quiebres reales preservados, CI con término de leverage + distribución t.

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
- **Sección 10**: Resumen de hallazgos v7 y limitaciones

---

## 1. El efecto derrame del turismo

### Pregunta
Cuando llegan más turistas, ¿se beneficia el resto de la economía?

### Respuesta corta
Sí, pero con un rezago de 5 a 6 meses. El turismo es un **leading indicator** del consumo interno. Esta relación es robusta: se mide entre series del panel, no depende del target PGB.

### Evidencia empírica

**Correlaciones con rezago (factor turismo vs series de demanda interna)**

| Serie | Correlación máxima | Rezago | p-value |
|---|---|---|---|
| Salario comercio | +0.423 | 5 meses | 2e-12 |
| Salario hoteles | +0.398 | 5 meses | 5e-11 |
| Salario minas | +0.355 | 5 meses | 6e-9 |
| Supermercado carnes | -0.456 | 6 meses | 2e-13 |
| Supermercado total | -0.386 | 6 meses | 1e-9 |
| Salario manufactura | -0.424 | 6 meses | 2e-12 |

**Por qué los salarios correlacionan positivo y los supermercados negativo**: el factor turismo tiene estacionalidad marcada (picos en verano). Los salarios suben cuando hay más actividad (correlación positiva con rezago). Los supermercados en cambio caen en verano porque los residentes viajan y compran menos (correlación negativa con rezago). Ambos confirman el mismo fenómeno: el turismo mueve la economía local con 5-6 meses de demora.

**Causalidad de Granger: el turismo predice la demanda interna**

De 15 series de demanda interna testeadas, **13 son Granger-causadas por el factor turismo** (p < 0.05 en al menos un rezago):

| Serie | Mejor p-value | Rezagos significativos |
|---|---|---|
| Supermercado carnes | 7.5e-22 | 2, 3, 4, 5, 6 |
| Supermercado ventas total | 7.3e-20 | 2, 3, 4, 5, 6 |
| Salario manufactura | 6.5e-22 | 1, 2, 3, 4, 5, 6 |
| Salario comercio | 2.9e-9 | 1, 2, 3, 4, 6 |
| Electricidad uso general | 6.0e-6 | 2, 3, 4, 5, 6 |

**Interpretación económica**: el turismo no es un compartimento aislado. Cuando hay buena temporada, los salarios del sector servicios suben, los comercios facturan más, y la recaudación impositiva aumenta. El efecto se siente con 5-6 meses de rezago.

### Descomposición de varianza

¿Cuánto de la variación de cada serie explica el turismo?

| Serie | R² | % varianza explicada |
|---|---|---|
| Salario comercio | 0.133 | 13.3% |
| Salario hoteles | 0.119 | 11.9% |
| Salario pesca | 0.112 | 11.2% |
| Salario minas | 0.085 | 8.5% |
| Salario manufactura | 0.050 | 5.0% |

**Conclusión**: el turismo explica entre 5% y 13% de la varianza de los salarios sectoriales. Este resultado justifica el peso de 8% del bloque turismo en el IMAEF (peso híbrido IIBB).

---

## 2. Interconexión entre los 3 bloques

### Pregunta
¿Los factores de demanda interna, turismo e industria son independientes o se influyen mutuamente?

### Respuesta corta
Los 3 factores son **prácticamente ortogonales en el mismo momento** (correlaciones < 0.07), pero **se Granger-causan entre sí con rezagos**. Es decir: no se mueven juntos hoy, pero lo que pasa en un bloque hoy predice lo que pasará en otro bloque en los próximos meses.

### Correlaciones contemporáneas

| Par | Correlación |
|---|---|
| Demanda interna ↔ Turismo | -0.038 |
| Demanda interna ↔ Industria | +0.029 |
| Turismo ↔ Industria | -0.065 |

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

| Serie | Correlación | Observaciones | Qué es |
|---|---|---|---|
| Empleo industria manufacturera | Alta | ~20 | Puestos en manufactura (trimestral) |
| Empleo privado total | Alta | ~20 | Empleo registrado total (trimestral) |
| Supermercado electrónicos | Moderada | ~26 | Ventas de electrónicos |
| Aéreo Ushuaia desembarcados | Moderada | ~24 | Pasajeros aéreos |

### Cambio v7 respecto a v6: el factor demanda interna ya no está dominado por salarios

En v6, el factor demanda_interna estaba dominado por salarios nominales deflactados por el IPC-GBA distorsionado (2007-2016). Las cargas de salarios eran las más altas del bloque.

En v7, con el deflactor corregido y desestacionalización STL, el factor demanda_interna está dominado por **series de empleo** (que son cantidades reales, no nominales deflactadas):

| Serie | Carga v7 | Bloque |
|---|---|---|
| Empleo privado total | +0.371 | demanda_interna |
| Empleo comercio | +0.355 | demanda_interna |
| Empleo transporte | +0.320 | demanda_interna |
| Tasa desocupación | -0.251 | demanda_interna |
| Salario comercio | +0.065 | demanda_interna |
| Salario manufactura | +0.063 | demanda_interna |

Los salarios siguen en el bloque pero con cargas pequeñas (+0.03 a +0.07). Esto es más robusto económicamente: el empleo captura actividad real sin el ruido del deflactor.

### Patrón
Las series con mayor correlación con el PGB son empleo industrial y supermercados electrónicos. La corrección del deflactor no alteró este ranking, pero sí mejoró la calidad del factor DI.

### Advertencia
Con solo 21 observaciones anuales, las correlaciones individuales pueden ser espurias. El bridge IMAEF (R²=28% simple, R²=64% multi-factor) es más robusto porque sintetiza 58 indicadores en un solo índice.

---

## 7. Episodios históricos identificados por el modelo

### Nota sobre cambio metodológico v7
En v6, cinco quiebres estructurales (crisis 2018, COVID 2020, régimen 2023, tarifas 2024) se **restaban de los indicadores** antes de estimar el DFM. Esto hacía que el IMAEF no mostrara las contracciones que el índice existe para medir, y desincronizaba el índice del PGB anual (que sí las tiene). En v7, los quiebres reales se **preservan** en el índice; solo se detectan automáticamente errores de medición genuinos (umbral z > 7).

### IMAEF nivel y ciclos (base 2004-2010 = 100)

| Año | IMAEF nivel | PGB crec. | Observación |
|---|---|---|---|
| 2015 | 84.3 | +4.8% | Última expansión sostenida |
| 2016 | 79.2 | -8.9% | Ajuste Macri, devaluación |
| 2017 | 76.8 | +4.1% | Recuperación parcial |
| 2018 | 71.7 | -11.5% | Crisis cambiaria |
| 2019 | 62.8 | -7.3% | Recesión pre-pandemia |
| 2020 | 53.3 | -8.0% | COVID |
| 2021 | 52.1 | +21.3% | Rebote estadístico COVID |
| 2022 | 51.7 | +3.6% | Recuperación |
| 2023 | 48.6 | -1.7% | Ajuste pre-electoral |
| 2024 | 41.7 | -12.0% | Plan de ajuste Milei |

### COVID-19 (2020)

- **Factor demanda interna**: el IMAEF promedio anual cayó de 62.8 a 53.3 (−15%), reflejando la paralización real. En v6 (con quiebres restados) esta caída aparecía parcialmente.
- **Factor industria**: los indicadores ZAL muestran interrupción de producción en el T2.
- **Recuperación**: el rebote estadístico de 2021 (+21.3% PGB) no está capturado eficientemente por el IMAEF (misalignment 2021-2022), posiblemente por la naturaleza atípica del rebote post-lockdown.

### Recesión 2024-2026

- **Factor industria**: tendencia descendente sostenida. La industria electrónica (ZAL) lleva el peso: ind_electronica_total y celulares son las cargas dominantes (+0.38).
- **IMAEF nivel**: cayó de 48.6 (2023) a 41.7 (2024) a ~35.7 (proyectado 2026), una contracción acumulada del ~27% desde 2023.
- **Nowcast 2026**: −7.4% (IC 90%: −26% a +11%). Sugiere contracción moderada, pero con alta incertidumbre — ver Sección 8.

### Señal roja 2024: desacople IMAEF/PGB

En 2024: IMAEF anual promedio = +0.185 (positivo leve), PGB = −12.0%. Este desacople sugiere que el IMAEF capturó mejor la segunda mitad del año (cuando hubo cierta estabilización) pero no el desplome de la primera mitad, que fue más severo de lo que las series mensuales disponibles mostraban. El indicador tiene limitaciones de oportunidad (ZAL con rezago de 14 meses).

---

## 8. Qué mirar para anticipar la economía

### Leading indicators (señales tempranas)

Basado en correlaciones con rezago y causalidades de Granger del panel v7:

| Indicador | Qué anticipa | Rezago | Fuerza |
|---|---|---|---|
| **Factor industria (IH lag1)** | PGB anual | 1 año | Fuerte (coef bridge +0.112) |
| **Factor demanda interna** | PGB anual | 0 (coincidente) | Fuerte (coef bridge +0.206) |
| **Factor industria** | Demanda interna | 1 mes | Muy fuerte (p < 1e-11) |
| **Factor industria** | Turismo | 5-6 meses | Fuerte (p < 1e-12) |
| **Factor turismo** | Demanda interna | 5-6 meses | Fuerte (p < 1e-10) |
| **Empleo privado total** | PGB | Coincidente | Carga DI +0.371 |
| **Ind. electrónica total** | PGB | Coincidente | Carga IH +0.383 |
| **Pernoctaciones Ushuaia** | Turismo | Coincidente | Carga T +0.385 |
| **Pasajeros aéreos Ushuaia** | Ventas supermercados | 3-6 meses | Moderada (p < 1e-8) |
| **Electricidad grandes demandas** | Recaudación IIBB | 2-3 meses | Moderada (p < 1e-6) |

### Señales para 2026 (con ZAL hasta mar-2026)

El nowcast multi-factor a enero-marzo 2026 muestra:
- Factor demanda_interna: −0.52 (promedio Q1 2026, contracción moderada)
- Factor industria: −1.64 (promedio Q1 2026, contracción fuerte)
- Factor turismo: +0.04 (prácticamente neutro)

**Nowcast PGB 2026**: −7.4% (IC 90%: −26% a +11%). El leverage term es alto (0.81, factor IH en zona extrema respecto al historial), lo que hace al CI muy ancho. Interpretación: el modelo señala contracción, pero con incertidumbre suficiente como para no descartar estabilización.

### Cómo usar esta info

1. **Si sube la industria hoy** → esperá que suba la demanda interna el próximo mes y el turismo en 5-6 meses.
2. **Si sube el turismo hoy** → esperá que suban los salarios y supermercados en 5-6 meses.
3. **Si suben los pasajeros aéreos** → esperá que suban las ventas de supermercados en 3-6 meses.
4. **Si cae la electricidad industrial** → esperá que caiga la recaudación en 2-3 meses.
5. **Si sube el empleo privado** → señal de que el factor DI está mejorando (indicador más confiable en v7).
6. **Si cae empleo AND industria simultáneamente** → doble señal recesiva; históricamente precede contracciones del PGB.

---

## 9. Patrones estacionales

### Turismo

| Mes | Tendencia |
|---|---|
| Dic-Mar | **Pico** (verano austral) |
| Jul | **Pico secundario** (vacaciones de invierno) |
| Abr-May | **Valle** |
| Ago-Nov | **Valle** |

**Amplitud**: el factor turismo oscila entre -2.2 y +3.2 desvíos estándar.

### Demanda interna

| Mes | Tendencia |
|---|---|
| Dic | **Pico** (aguinaldo, fin de año) |
| Mar | **Pico secundario** (vuelta a clases) |
| Ene-Feb | **Valle** (vacaciones) |
| Jul | **Valle** |

**Amplitud**: oscila entre -2.7 y +2.4 desvíos estándar.

### Industria

| Patrón | Descripción |
|---|---|
| Poca estacionalidad | Responde más a shocks externos |
| Volatilidad | Desvío 1.168 (vs 0.985 de turismo y 1.085 de demanda) |
| Picos en rezago 12 | Estacionalidad anual débil (PACF = +0.423) |

**Nota v7**: con desestacionalización STL activada (v7), los patrones estacionales residuales de los factores son más limpios. Las series cortas (< 36 obs) no se desestacionalizan y pueden aportar estacionalidad residual al factor.

---

## 10. Resumen de hallazgos v7 y limitaciones

### Principales hallazgos de las correcciones v7

#### A. El deflactor corregido eliminó el sesgo de signo en los salarios

En v6, el factor demanda_interna tenía el **coeficiente negativo** en el bridge multi-factor (−0.112), lo cual sugería que más demanda interna se asociaba con menor crecimiento del PGB. Esta contradicción económica provenía del deflactor INDEC, que subestimaba la inflación 10-20pp anuales en 2007-2016, haciendo que los salarios nominales parecieran "crecer en términos reales" artificialmente en años de contracción.

Con el deflactor Cavallo/IPC San Luis:
- **Demanda interna**: −0.112 → **+0.206** (signo económicamente correcto)
- **Turismo**: −0.133 → **+0.076** (signo correcto)
- **Industria**: +0.426 → +0.076 (se redistribuye entre factores)

Todos los coeficientes son ahora positivos y económicamente interpretables: más actividad en cualquier bloque se asocia con más crecimiento del PGB.

#### B. R² del bridge simple mejoró de 14% a 28%

La corrección del deflactor y la desestacionalización STL mejoraron sustancialmente la correlación IMAEF→PGB. La hipótesis de Stock & Watson (2002) — que los indicadores de actividad resumidos en un factor deben correlacionar con el producto — se verifica ahora de forma más robusta.

| Modelo | R² v6 | R² v7 | Δ |
|---|---|---|---|
| Bridge simple (OLS) | 14% | 28% | +14pp |
| Bridge multi-factor (Ridge) | 68% | 64% | −4pp (redistribución interna) |

#### C. El IMAEF ahora muestra las recesiones correctamente

Al preservar los quiebres reales (crisis 2018, COVID 2020, régimen 2023), el índice mensual muestra las contracciones que el PGB anual también registra. Esto es fundamental para el producto operativo: un índice de actividad que no muestra las recesiones no es útil como señal de alerta.

#### D. CI del nowcast: significativamente más ancho para 2026

El CI anterior usaba `residual_std × sqrt(12/n_months)` con distribución normal. El v7 usa la fórmula correcta de predicción OLS:

`se = σ × sqrt(1 + 1/n + (x₀ − x̄)² / Sxx)`

Con distribución t(n−2). Para 2026, el factor industria está a ~2 desvíos estándar del promedio histórico, generando un **leverage alto (0.81)**. El CI correcto para 2026 es **−26% a +11%** (amplitud 37pp), aproximadamente 2.5× más ancho que el de v6 para ese año. Esto refleja honestamente la incertidumbre al proyectar con datos fuera del rango histórico.

### Performance actual (LOYO con fuga — reemplazar con recursiva)

| Modelo | RMSE | Dir. acc. |
|---|---|---|
| RandomWalk | 0.143 | 0.50 |
| HistMean | 0.133 | 0.55 |
| Bridge simple | 0.130 | 0.70 |
| Bridge multi-factor | **0.115** | **0.70** |

**Advertencia**: estas métricas siguen siendo LOYO con fuga (el DFM se estima una vez sobre toda la muestra). La RMSE recursiva verdadera (estimación en curso) será mayor. El umbral de skill real es superar a HistMean por más de 1 error estándar (~0.02). La directional accuracy 0.70 (vs base 0.55) es la métrica más confiable.

### Limitaciones que persisten

**Muestra pequeña del PGB anual**
- 21 observaciones anuales (2004-2024). Los intervalos de confianza son muy amplios.
- La evaluación LOYO tiene solo 20 predicciones; el error estándar de la RMSE es ~0.02.
- Ninguna diferencia menor a ~1 ES debe interpretarse como mejora real.

**Desacople IMAEF/PGB en 2021-2022 y 2024**
- 2021: IMAEF promedio = −0.1 (casi neutro) pero PGB = +21.3% (rebote estadístico COVID).
- 2024: IMAEF promedio = +0.19 pero PGB = −12.0%.
- El IMAEF mensual capta movimientos intra-anuales; el PGB anual captura el promedio del año. En años con ciclos muy asimétricos (caída fuerte en H1, recuperación en H2), el IMAEF anual puede divergir del PGB.

**Rezago ZAL (14 meses)**
- Los datos de empleo en minas y canteras llegan con hasta 14 meses de rezago.
- El nowcast 2026 se basa en solo 3 meses (ene-mar) y no captura los últimos 14 meses de ZAL.
- Esta incertidumbre específica no está en la RMSE histórica y debe reportarse por separado.

**Causalidad de Granger ≠ causalidad real**
- Granger-causalidad significa "ayuda a predecir", no "causa en el sentido físico".

**Pesos híbridos**
- Los pesos (industria 53%, demanda 39%, turismo 8%) son una solución pragmática. El turismo captura el derrame de forma aproximada; la asignación exacta requeriría una Cuenta Satélite de Turismo completa.

**Datos bancarios** (depósitos, préstamos)
- Desde v7 se tratan como trimestrales nativos (NaN en meses no-trimestre). El Kalman interpola. Esto es metodológicamente correcto pero reduce la cantidad de observaciones por trimestre.

### Qué es válido en esta guía

| Sección | Estado v7 | Motivo |
|---|---|---|
| 1. Efecto derrame turismo | **Válido** | Correlaciones y Granger entre series del panel |
| 2. Interconexión bloques | **Válido** | Granger entre factores, no depende del target |
| 3. PACF de factores | **Válido** | Propiedad intrínseca de los factores |
| 4. Granger Scan | **Válido** | Correlaciones entre series del panel |
| 5. VAR IRF | **Válido (parcial)** | Dirección/horizonte ok; magnitudes cambiarán |
| 6. Indicadores coincidentes | **Mejorado** | Factor DI ahora correcto; R² 28% vs 14% |
| 7. Episodios históricos | **Mejorado** | Recesiones preservadas en el índice |
| 8. Leading indicators | **Válido** | Basado en Granger + loadings v7 |
| 9. Patrones estacionales | **Válido** | PACF de factores, no depende del target |
| Nowcast 2026 | **Exploratorio** | CI ancho, ZAL extrapolado, n=21 |

---

## Apéndice: archivos de datos

Todos los resultados están en `data/analytics/`:

| Archivo | Contenido |
|---|---|
| `imaef_monthly.parquet` | IMAEF + 3 factores mensuales (268 meses) |
| `target_pgb_annual.parquet` | PGB anual oficial (21 obs) |
| `indicators_m.parquet` | 58 indicadores mensuales (v7: SA + trimestral nativo) |
| `dfm_loadings.csv` | Cargas factoriales (63 params, 5 duales) |
| `bridge_pgb_diagnostics.csv` | Bridge simple: R²=28%, β=0.167 |
| `bridge_pgb_multifactor_diagnostics.csv` | Bridge multi-factor: R²=64%, todos coefs positivos |
| `pgb_annual_nowcast.csv` | Nowcast PGB 2026: −7.4% (IC: −26% a +11%) |
| `eval_table_annual.csv` | LOYO: RW 0.143 / Media 0.133 / Simple 0.130 / Multi 0.115 |
| `imaef_revisions_detail.csv` | Revisiones del IMAEF mensual por vintage (Fase D) |
| `imaef_revisions_summary.csv` | MAR por lag (1, 3, 6, 12 meses) |
| `modeling_transforms.csv` | Metadata indicadores: SA aplicado, es_trimestral |
| `structural_breaks_detected.csv` | Quiebres detectados automáticamente (umbral z>7) |
| `ipc_deflator.parquet` | Deflactor IPC empalmado: GBA 2004-2006, privado 2007-2016, Patagonia 2017-2026 |

### Fuentes del deflactor IPC (v7)

| Período | Fuente | Inflación anual implícita |
|---|---|---|
| 2004-2006 | IPC-GBA INDEC (sin intervención) | ~5-7% |
| 2007-2015 | Cavallo & Bertolotto (2016) / PriceStats | ~14-38% (vs INDEC 6-24%) |
| 2016 | INDEC nueva metodología (IPC Nacional) | ~41% |
| 2017-2026 | IPC Patagonia IPIEC (base dic 2016=100) | oficial provincial |
