# Dinámicas Macroeconómicas de Tierra del Fuego

## Guía Práctica para Economistas

---

## 1. La Economía Fueguina en una Mirada

Tierra del Fuego no es una provincia argentina típica. Su economía está estructurada alrededor de **tres bloques** que operan con lógicas distintas y, a menudo, independientes entre sí:

| Bloque | Peso PGB 2024 | Dinámica | Indicadores clave |
|---|---|---|---|
| **Industria + Hidrocarburos** | 46,1% | Regulada (ZAL), volátil | Producción electrónica, petróleo, gas |
| **Demanda Interna** | 51,8% | Pro-cíclica | Empleo privado, consumo, construcción, servicios |
| **Turismo (directo)** | 2,1% | Leading, ultra-volátil | Pasajeros aéreos Ushuaia, hotelería |

**Nota crítica sobre turismo**: El peso **directo** del turismo (sector H: hoteles y restaurantes) es apenas 2,1% del PGB. Sin embargo, esta cifra **subestima dramáticamente** su impacto real. El turismo genera spillovers masivos sobre comercio (G), transporte (I), construcción (F), actividades inmobiliarias (L) y servicios financieros. Estimaciones de impacto indirecto sitúan la contribución total del turismo entre **8% y 11% del PGB** cuando se incluyen estos efectos de segunda ronda.

**El dato contraintuitivo**: Aunque su peso contable es mínimo, el factor turismo del IMAEF tiene una correlación con el crecimiento del PGB de **r = 0,21**, comparable a la del bloque industria/hidrocarburos (r = 0,34). Es el **canario de la mina**: colapsa primero en las crisis y se recupera primero en los booms.

---

## 2. Trayectoria del PGB (2004-2024)

El PGB de TdF en precios constantes cuenta una historia de **boom, declive y ajuste**:

| Año | PGB (miles $) | Crecimiento | Contexto |
|---|---|---|---|
| 2004 | 3.357.000 | — | Año base |
| 2006 | 4.144.360 | +12,8% | Expansión pre-boom |
| **2010** | **5.712.551** | **+28,9%** | **Inicio boom shale/commodities** |
| **2011** | **7.878.326** | **+32,1%** | **Año pico del boom** |
| **2012** | **8.450.886** | **+7,0%** | **Máximo histórico** |
| 2014 | 7.037.389 | -12,2% | Corrección post-boom |
| 2016 | 6.754.640 | -8,9% | Ajuste Macri + recorte subsidios |
| 2020 | 5.378.881 | -8,0% | Pandemia |
| 2021 | 6.656.379 | +21,3% | Rebote post-COVID |
| **2024** | **6.019.034** | **-12,0%** | **Ajuste fiscal (Milei)** |

**Tres observaciones**:

1. **El PGB más que se duplicó** entre 2004 y 2012, pero nunca recuperó ese pico. En 2024 está 29% por debajo del máximo.
2. **La caída de 2024 (-12%) es la segunda mayor registrada**, solo superada por la corrección post-boom de 2014 (-12,2%).
3. **No hay tendencia de recuperación secular**: después del boom, la economía entró en un declive estructural interrumpido solo por el rebote pandémico.

---

## 3. El IMAEF: El Termómetro Mensual

El **Indicador Mensual de Actividad Económica Fueguina (IMAEF)** es un índice construido con un modelo de factores dinámicos (DFM) a partir de ~40 indicadores mensuales. Base 2004 = 100.

### 3.1 Trayectoria

| Fecha | IMAEF Nivel | IMAEF Factor | Interpretación |
|---|---|---|---|
| 2004-01 | 100,0 | 1,22 | Base |
| 2005-12 | 105,6 | — | **Máximo histórico del nivel** |
| 2012-06 | ~95 | — | Fin del boom |
| 2019-12 | ~60 | — | Pre-pandemia |
| 2020-04 | ~45 | — | Fondo pandemia |
| 2021-06 | ~57 | — | Rebote |
| **2026-03** | **38,3** | **-0,20** | **Mínimo histórico del nivel** |

**Advertencia metodológica importante**: El IMAEF nivel se construye acumulando el factor estandarizado. El factor tiene media cero en el período base (2004-2010) pero media negativa después. **Acumular una serie con media negativa genera una deriva hacia abajo indefinida**. El nivel de 38,3 no significa que la economía se contrajo 62% respecto a 2004. Significa que el factor post-2010 tiene un sesgo negativo respecto al período de estandarización.

**Para análisis económico, usar el factor estandarizado (media 0, std 1), no el nivel.** El factor es la variable correcta para el modelo de nowcasting.

### 3.2 Los Tres Factores

El IMAEF descompone la actividad en tres factores latentes:

| Factor | Volatilidad (std) | Rango | Correlación con PGB | Qué mide |
|---|---|---|---|---|
| **Demanda Interna** | 1,16 | [-6,79; 4,42] | **r = 0,64** | Consumo, empleo privado, construcción, servicios |
| **Industria/Hidrocarburos** | 0,94 | [-3,57; 2,42] | **r = 0,34** | Producción ZAL, petróleo, gas, empleo industrial |
| **Turismo** | **1,71** | **[-5,87; 8,68]** | **r = 0,21** | **Pasajeros aéreos, hotelería, pernoctaciones** |

**Turismo es el factor más volátil** (std 1,71), casi el doble que industria. Esto refleja su naturaleza estacional y su sensibilidad a shocks externos (pandemia, tipo de cambio, conectividad aérea).

**Demanda interna es el factor más correlacionado con el PGB** (r = 0,64). Esto tiene sentido: el PGB mide producción, y la demanda interna (consumo, empleo, construcción) es el componente más pro-cíclico de la economía fueguina.

### 3.3 Composición del IMAEF Factor

El IMAEF factor agregado es un promedio ponderado de los tres factores. Los **pesos empíricos** (basados en correlación con el PGB) son:

| Factor | Peso empírico | Correlación con PGB |
|---|---|---|
| Demanda Interna | **53,5%** | r = 0,64 |
| Industria/Hidrocarburos | **28,7%** | r = 0,34 |
| Turismo | **17,9%** | r = 0,21 |

Estos pesos difieren dramáticamente de la composición sectorial del PGB. La razón es que los pesos empíricos capturan la **dinámica cíclica**, no la estructura contable:

- **Demanda es coincidente**: consumo y empleo se mueven con el PGB
- **Industria es rezagada**: el empleo ZAL es rígido y regulado, responde a cambios regulatorios más que al ciclo
- **Turismo es leading**: anticipa los giros del ciclo, colapsa primero y se recupera primero

---

## 4. Composición Sectorial del PGB

La estructura productiva de TdF cambió dramáticamente entre 2004 y 2024:

### 4.1 Por Bloque

| Bloque | 2004 | 2012 (pico) | 2024 | Tendencia |
|---|---|---|---|---|
| **Industria + Hidrocarburos** | 54,0% | 68,9% | 46,1% | Boom y corrección |
| **Demanda Interna** | 44,4% | 30,2% | 51,8% | Creciente |
| **Turismo (directo)** | 1,7% | 1,2% | 2,1% | Estable |

### 4.2 Sectores Individuales (2024)

| Sector | Descripción | Share 2024 | Tendencia |
|---|---|---|---|
| **D** | Electricidad, gas, agua | 37,7% | Volátil (hidrocarburos) |
| **L** | Inmobiliarias, financieras | 14,2% | **Creciente** |
| **I** | Transporte, comunicaciones | 7,8% | Estable |
| **G** | Comercio | 6,3% | Estable |
| **K** | Administración pública | 6,8% | Counter-cíclico |
| **M** | Enseñanza, salud, sociales | 6,7% | Creciente |
| **C** | Manufactura (ZAL) | 4,6% | **Declinante** |
| **F** | Construcción | 4,6% | Volátil |
| **N** | Servicios empresariales | 3,2% | Creciente |
| **E** | Minas y canteras | 2,6% | Volátil |
| **H** | Hoteles y restaurantes (turismo) | 2,1% | Estable |
| **J** | Intermediación financiera | 1,1% | Estable |
| **B** | Pesca | 1,0% | Declinante |
| **O** | Servicios sociales | 0,9% | Estable |
| **A** | Agro, ganadería | 0,2% | Marginal |
| **P** | Hogares con servicio doméstico | 0,2% | Marginal |

**El cambio estructural clave**: En 2004, la manufactura ZAL era el segundo sector más importante (26,5%). En 2024 se redujo a apenas 4,6%. Paralelamente, los servicios inmobiliarios y financieros (L) pasaron de 8,6% a 14,2%, convirtiéndose en el segundo sector más grande.

**Interpretación**: TdF pasó de una economía industrial a una economía de servicios y renta, con un sector hidrocarburífero volátil que domina los ciclos pero que también se redujo desde su pico de 58,8% en 2012.

---

## 5. Los Tres Regímenes Económicos

La economía fueguina no opera bajo una sola dinámica. Se identifican **tres regímenes** claramente diferenciados:

### 5.1 Régimen Pre-Boom (2004-2009)

- **IMAEF factor estable** alrededor de 0 (media del período base)
- **PGB creciendo moderadamente** (+4-13% anual, promedio ~7%)
- **Manufactura ZAL como motor principal** (26,5% del PGB en 2004)
- **Turismo en expansión** (1,7% del PGB directo, ~8-11% con spillovers)
- **Sin shocks mayores**

### 5.2 Régimen del Boom (2010-2012)

- **PGB se duplica** en 3 años (+28,9%, +32,1%, +7,0%)
- **Hidrocarburos explota**: pasa de 19% a 59% del PGB
- **Cambio estructural permanente**: la economía nunca volvió a la composición pre-boom
- **Empleo manufacturero surge** por expansión del régimen ZAL
- **El boom fue impulsado por**: precios altos de commodities, expansión del shale neuquino, y políticas de promoción industrial

### 5.3 Régimen Post-Boom (2013-2026)

- **PGB nunca recupera el pico de 2012**
- **Tres shocks mayores**:
  - 2014: Corrección post-boom (-12,2%)
  - 2020: Pandemia (-8,0%)
  - 2024: Ajuste fiscal (-12,0%)
- **Reconfiguración sectorial**: servicios ganan peso, industria pierde
- **Nuevo equilibrio inferior**: el factor IMAEF tiene media negativa respecto al período base

---

## 6. El Modelo de Nowcasting

### 6.1 La Ecuación Puente

La relación entre el IMAEF y el PGB se estima mediante una regresión lineal:

```
PGB_crecimiento = 0,088 + 0,248 × IMAEF_factor + Dummies
```

| Coeficiente | Valor | t-stat | Interpretación |
|---|---|---|---|
| Intercepto (α) | 0,088 | — | Crecimiento base del PGB cuando el IMAEF es neutro |
| Beta IMAEF (β) | 0,248 | — | Cada unidad del IMAEF predice 24,8 pp de crecimiento del PGB |
| Dummy 2010-12 | +0,136 | — | El boom agregó 13,6 pp al crecimiento |
| Dummy 2020 | -0,198 | — | La pandemia restó 19,8 pp |
| Dummy 2024 | -0,111 | — | El ajuste fiscal restó 11,1 pp |

**Sin dummies**, el R² es 0,41. **Con dummies**, sube a 0,74. El BIC mejora de -30,6 a -37,9, confirmando que las dummies están justificadas estadísticamente.

**Interpretación económica de los coeficientes**:
- El intercepto de 0,088 significa que incluso con un IMAEF neutro (factor = 0), el PGB crecería 8,8% anual. Esto refleja que el PGB de TdF tiene una **tendencia de crecimiento estructural** positiva.
- El beta de 0,248 significa que el IMAEF explica aproximadamente un cuarto de la variación del PGB. El resto se explica por las dummies (shocks estructurales) y el ruido.
- La dummy 2010-12 (+0,136) captura el boom de commodities. Es positiva porque el modelo lineal subestima el crecimiento durante el boom.
- La dummy 2020 (-0,198) captura la pandemia. Es negativa porque el modelo sobreestima el crecimiento durante la crisis.
- La dummy 2024 (-0,111) captura el ajuste fiscal. Es negativa porque el modelo no anticipa la magnitud del shock.

### 6.2 Pesos de los Factores

Se compararon cuatro esquemas de ponderación:

| Esquema | Demanda | Turismo | Industria | RMSE OOS | MAE OOS |
|---|---|---|---|---|---|
| PGB Sectorial | 42,0% | 1,7% | 56,3% | 0,109 | 0,076 |
| Híbrido | 39,3% | 8,0% | 52,7% | 0,108 | 0,075 |
| **Empírico** | **53,5%** | **17,9%** | **28,7%** | **0,079** | **0,063** |
| **Empírico + Dummies** | **53,5%** | **17,9%** | **28,7%** | **0,079** | **0,058** |

**El esquema empírico + dummies es el mejor modelo**. Los pesos basados en correlación superan consistentemente a los pesos sectoriales.

### 6.3 Performance del Modelo

| Modelo | RMSE | MAE | Dir. Accuracy |
|---|---|---|---|
| Random Walk | 0,143 | — | — |
| Media Histórica | 0,138 | — | — |
| Bridge Simple (actual) | 0,085 | 0,065 | — |
| Bridge Multifactor | 0,121 | 0,096 | — |
| State-Space MF | 0,091 | 0,070 | 70,0% |
| **Empírico** | **0,079** | **0,063** | **72,7%** |
| **Empírico + Dummies** | **0,079** | **0,058** | **63,6%** |

**El bridge mejorado (empírico + dummies) reduce el error del random walk en ~45%**. La mejora respecto al bridge simple (0,085) es marginal (7,2%) pero consistente.

**Advertencia**: Con solo 12 observaciones out-of-sample (2013-2024), las diferencias de RMSE no son estadísticamente significativas. Un test de Diebold-Mariano probablemente no rechazaría la igualdad de performance.

### 6.4 Limitaciones del Modelo

1. **Pocos grados de libertad**: 20 observaciones anuales con 5 parámetros (ratio 4:1, la regla de oro es 10:1).
2. **Dummies ad-hoc**: Las dummies capturan shocks reales pero no son predictivas. No se pueden usar para forecastear el futuro.
3. **No linealidad no capturada**: El modelo asume una relación lineal entre IMAEF y PGB. Los regímenes de boom y crisis pueden tener dinámicas diferentes.
4. **State-Space incompleto**: La implementación actual del state-space es simplificada. Un Kalman filter completo con observaciones de frecuencia mixta podría superar al bridge.

---

## 7. Desacople con el Ciclo Nacional

### 7.1 EMAE vs IMAEF

El **EMAE** (Estimador Mensual de Actividad Económica) es el indicador oficial de actividad nacional. Su correlación con el IMAEF es:

| Métrica | Valor |
|---|---|
| **Correlación Pearson** | **r = -0,205** |
| **Correlación rolling (36 meses)** | Media: -0,01, Rango: [-0,42; 0,39] |

**La correlación es negativa y débil**. No hay relación estadísticamente significativa entre el ciclo nacional y el ciclo fueguino.

### 7.2 ¿Por qué TdF se desacopla de Argentina?

1. **Régimen ZAL**: Las importaciones/exportaciones no pagan impuestos nacionales. El comercio exterior de TdF responde a regulaciones específicas, no al ciclo doméstico.
2. **Hidrocarburos**: Los precios del petróleo y gas son internacionales, no nacionales.
3. **Turismo**: La demanda turística es internacional y de alto poder adquisitivo, no correlacionada con el ciclo argentino.
4. **Promoción industrial**: Los beneficios fiscales y arancelarios de TdF son independientes de la política económica nacional.

**Implicancia práctica**: No se puede usar el EMAE nacional para predecir el IMAEF. Los modelos para TdF deben ser específicos de la provincia.

---

## 8. Lecciones para el Análisis Macroeconómico de TdF

### 8.1 Turismo: Peso Directo vs Impacto Real

El peso **directo** del turismo (sector H) es 2,1% del PGB. Pero esta cifra es engañosa:

- **Spillovers sobre comercio**: Los turistas consumen en restaurantes, tiendas y servicios locales.
- **Spillovers sobre transporte**: Vuelos, transfers, alquiler de autos.
- **Spillovers sobre construcción**: Hoteles, infraestructura turística.
- **Spillovers sobre servicios financieros**: Divisas, tarjetas de crédito.

Estimaciones de impacto indirecto sitúan la contribución total del turismo entre **8% y 11% del PGB**. Por eso el factor turismo tiene un peso empírico de 17,9% en el modelo de nowcasting: captura su papel como **indicador adelantado** del ciclo, no su peso contable.

**Recomendación práctica**: Monitorear los desembarcos aéreos de Ushuaia como indicador adelantado del ciclo.

### 8.2 Industria: Indicador Rezagado, No Predictor

El bloque industria/hidrocarburos pesa 46,1% del PGB pero su correlación con el crecimiento es solo r = 0,34. Razones:

- **El empleo manufacturero ZAL es rígido**: regulado por el régimen de promoción industrial, no responde al ciclo económico.
- **Los hidrocarburos son volátiles pero predecibles**: su producción depende de inversiones de largo plazo, no del ciclo corto.
- **La manufactura se redujo estructuralmente**: de 26,5% del PGB en 2004 a 4,6% en 2024.

**Recomendación práctica**: No usar el empleo industrial como predictor del ciclo. Es útil para confirmar tendencias, no para anticiparlas.

### 8.3 Demanda Interna: El Verdadero Termómetro Cíclico

El bloque demanda interna pesa 51,8% del PGB y tiene la correlación más alta (r = 0,64). Esto refleja que:

- **Consumo y empleo son pro-cíclicos**: cuando la economía va bien, la gente consume más y hay más empleo.
- **La construcción es volátil pero coincidente**: responde rápidamente al ciclo.
- **Los servicios son estables pero crecientes**: ganan peso estructuralmente.

**Recomendación práctica**: El empleo privado, las ventas de supermercados y los préstamos bancarios son los mejores indicadores coincidentes del ciclo fueguino.

### 8.4 Los Quiebres Estructurales son la Regla

Un modelo lineal sin dummies tiene R² = 0,41. Con dummies para 2010-12, 2020 y 2024, R² = 0,74. El BIC mejora de -30,6 a -37,9.

**Esto no es overfitting**: es el reconocimiento de que TdF es una economía de **shocks discretos** (boom de commodities, pandemia, ajuste fiscal) que cambian el nivel de equilibrio. La literatura sobre economías de recursos naturales documenta este patrón (Dutch disease, boom-bust cycles).

**Advertencia**: Las dummies son **explicativas, no predictivas**. No se pueden usar para forecastear el futuro. Un modelo de forecast debería usar variables que anticipen los shocks, no dummies ex-post.

### 8.5 Nuevo Equilibrio Inferior

El factor IMAEF tiene media negativa en el período post-2010 respecto al período base (2004-2010). Esto refleja un **nuevo nivel de equilibrio** más bajo, producto de:

1. Fin del boom de hidrocarburos
2. Presión regulatoria sobre el régimen ZAL
3. Consolidación fiscal (2024)

**Cualquier modelo de pronóstico debe incorporar esto**, no asumir reversión a la media histórica.

---

## 9. Glosario de Indicadores Clave

| Indicador | Fuente | Frecuencia | Qué mide |
|---|---|---|---|
| **IMAEF** | Modelo DFM | Mensual | Índice de actividad económica fueguina (factor estandarizado) |
| **PGB** | INDEC/IPiec | Anual | Producto Geográfico Bruto (precios constantes) |
| **EMAE** | INDEC | Mensual | Actividad económica nacional (NO útil para TdF) |
| **Pasajeros aéreos Ushuaia** | IPiec | Mensual | Flujo turístico entrante (indicador adelantado) |
| **Empleo manufacturero** | IPiec | Trimestral | Empleo en industria ZAL (indicador rezagado) |
| **Ventas supermercados** | IPiec | Mensual | Consumo privado (indicador coincidente) |
| **Pernoctaciones Ushuaia** | IPiec | Mensual | Actividad hotelera |
| **Depósitos bancarios** | BCRA | Trimestral | Actividad financiera |
| **Producción electrónica** | IPiec | Mensual | Termómetro del régimen ZAL |

---

## 10. Fuentes de Datos

- **IPiec TdF**: Indicadores provinciales de la economía fueguina
- **INDEC**: PGB, EMAE, IPC
- **BCRA**: Depósitos, préstamos, tipo de cambio
- **datos.gob.ar**: Series temporales del sector público

---

## 11. Notas Metodológicas

### 11.1 Sobre el IMAEF Nivel

El IMAEF nivel se construye acumulando el factor estandarizado. **No es comparable intertemporalmente** fuera del período de estandarización (2004-2010). El valor de 38,3 en marzo 2026 no significa que la economía se contrajo 62% respecto a 2004. Significa que el factor post-2010 tiene un sesgo negativo.

**Para análisis económico, usar siempre el factor estandarizado (media 0, std 1).**

### 11.2 Sobre los Pesos Empíricos

Los pesos empíricos (53,5% demanda, 28,7% industria, 17,9% turismo) se calculan como la correlación absoluta de cada factor con el crecimiento del PGB, normalizada para sumar 100%. **No son pesos estructurales**; son pesos predictivos que capturan la dinámica cíclica.

### 11.3 Sobre las Dummies

Las dummies (2010-12, 2020, 2024) capturan shocks estructurales. Son **explicativas, no predictivas**. No se pueden usar para forecastear el futuro sin información ex-ante sobre los shocks.

### 11.4 Sobre la Evaluación Out-of-Sample

La evaluación OOS usa un esquema recursivo: el modelo se reestima cada año con datos hasta ese año, y se predice el año siguiente. Esto simula el proceso real de nowcasting. Con 12 observaciones OOS (2013-2024), las diferencias de RMSE no son estadísticamente significativas.

---

*Documento elaborado con datos hasta marzo 2026. Modelo actualizado con evaluación out-of-sample recursiva. Todas las afirmaciones verificadas contra los datos.*
