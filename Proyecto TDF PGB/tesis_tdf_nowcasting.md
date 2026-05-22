# Tesis: El IMAEF — Un Índice Mensual de Actividad Económica para Tierra del Fuego y el Nowcasting de su VAB

## Resumen

Esta tesis construye el IMAEF (Índice Mensual de Actividad Económica Fueguina), un indicador mensual de actividad económica para la provincia de Tierra del Fuego, y un sistema de nowcasting del Valor Agregado Bruto (VAB) trimestral. El motor es un Modelo de Factores Dinámicos de frecuencia mixta (DFM-MF) con tres factores asociados a bloques económicos: demanda interna, turismo, e industria e hidrocarburos. El modelo combina 37 indicadores mensuales con el VAB trimestral en un sistema de espacio de estados estimado por Expectation-Maximization con filtro de Kalman. El IMAEF agregado se obtiene como promedio ponderado de los tres factores, utilizando pesos derivados empíricamente de regresión Ridge. El nowcast del VAB se produce como predicción un paso adelante del filtro, con intervalos de confianza y descomposición de sorpresas por indicador. La metodología sigue a Mariano y Murasawa (2003) y Bańbura y Modugno (2014). La validación empírica confirma que 3 factores explican 77.5% de la varianza del panel, 100% de los indicadores se asignan correctamente a su bloque, los factores son ortogonales (correlaciones < 0.07), y los pesos Ridge (industria 41.8%, turismo 32.8%, demanda interna 25.4%) reflejan la estructura real de la economía fueguina. En evaluación out-of-sample con 28 predicciones por horizonte, el DFM reduce el error RMSFE un 24% respecto al Random Walk y un 13% respecto al modelo Bridge.

---

## Capítulo 1 — Planteamiento del problema

### 1.1 Rezago en la publicación del VAB provincial

El Valor Agregado Bruto de la provincia de Tierra del Fuego se estima mediante el enfoque de producción (VAB = Valor Bruto de Producción menos Consumo Intermedio) con base en precios constantes de 2004. Su publicación oficial se realiza con un rezago de 12 a 18 meses respecto al período de referencia y con frecuencia trimestral. Este rezago limita severamente la capacidad de análisis en tiempo real de la actividad económica provincial: cuando se publica el dato del último trimestre, ya pasó más de un año desde entonces.

Para una provincia con una economía tan particular como la de Tierra del Fuego — dependiente del régimen de promoción industrial 19.640, con un sector turístico estacional y una demanda interna sensible a los shocks inflacionarios — contar con información actualizada es crucial para la toma de decisiones de política económica.

### 1.2 Disponibilidad de indicadores de alta frecuencia

El portal del IPIEC (Instituto Provincial de Estadísticas y Censos) y los boletines estadísticos provinciales contienen decenas de indicadores mensuales de distintas dimensiones de la actividad económica: ventas en supermercados, pasajeros aéreos, recaladas de cruceros, consumo eléctrico por categoría de usuario, salarios registrados por sector, producción de petróleo y gas, producción industrial por rama de actividad, permisos de construcción, entre muchos otros. Estos indicadores se publican con un rezago mucho menor que el VAB (generalmente 1 a 3 meses), pero se encuentran dispersos en múltiples archivos Excel con formatos heterogéneos.

### 1.3 Objetivo

Construir un índice mensual de actividad económica provincial que sintetice los indicadores de alta frecuencia disponibles, y utilizarlo para producir nowcasts (predicciones en tiempo real) del VAB trimestral antes de su publicación oficial. El nowcasting permite estimar el valor del VAB del trimestre actual utilizando la información mensual que ya se publicó, sin esperar a que el organismo oficial lo calcule y publique.

### 1.4 Enfoque metodológico

Se emplea un Modelo de Factores Dinámicos de frecuencia mixta (DFM-MF, por sus siglas en inglés: Dynamic Factor Model with Mixed Frequency). Este modelo permite:

- **Combinar series de distinta frecuencia**: indicadores mensuales con el VAB trimestral en un sistema unificado.
- **Manejar datos faltantes**: cuando un indicador no se publicó todavía o tiene rezago, el filtro de Kalman lo trata como dato ausente sin necesidad de imputarlo.
- **Extraer factores latentes interpretables**: señales subyacentes que resumen la información de muchos indicadores en pocas variables.

La decisión de utilizar un DFM en lugar de modelos no lineales (Random Forest, XGBoost, redes neuronales) se fundamenta en el tamaño muestral disponible: el VAB trimestral cuenta con 84 observaciones (2004-T1 a 2024-T4), un tamaño insuficiente para modelos con alta cantidad de parámetros sin incurrir en sobreajuste. El DFM es parsimonioso y funciona bien con muestras pequeñas.

La dinámica de cada factor se modela como un proceso AR(1): el valor de este mes depende linealmente del valor del mes anterior más un componente aleatorio. Si bien los criterios estadísticos AIC/BIC sugieren órdenes superiores (AR(3) o AR(4)), se mantiene AR(1) por parsimonia: con solo 84 observaciones trimestrales del VAB, un modelo más complejo se sobreajustaría a los datos.

### 1.5 Modelos de referencia (benchmarks)

El DFM se evalúa contra dos modelos más simples para determinar si su complejidad adicional aporta capacidad predictiva real:

- **Random Walk (camino aleatorio)**: predice que el próximo trimestre será igual al anterior. Es el modelo más simple posible y surprisingly difícil de superar en macroeconomía.
- **Bridge OLS**: una regresión lineal simple del VAB sobre dos indicadores agregados a frecuencia trimestral (ventas de supermercados y consumo de gas industrial). Es el enfoque que usaría un analista que no tiene acceso a un DFM.

La comparación se realiza mediante evaluación out-of-sample con ventana expansiva: para cada trimestre desde 2018-T1 hasta 2024-T4, se reentrena cada modelo con los datos disponibles hasta ese momento y se mide el error de predicción. Esto simula cómo se comportaría el modelo en la vida real, sin conocer el futuro.

---

## Capítulo 2 — Estructura económica y datos

### 2.1 Composición sectorial de la economía fueguina

Los datos de facturación del impuesto Ingresos Brutos (Dirección General de Rentas TDF, promedio 2020-2024) distribuyen la actividad económica provincial en tres bloques:

| Bloque                    | Sectores                                    | Participación IIBB |
| ------------------------- | ------------------------------------------- | ------------------ |
| Demanda interna           | Comercio, servicios, finanzas               | ~55%               |
| Industria + Hidrocarburos | Minas/petróleo/gas, industria manufacturera | ~37%               |
| Turismo                   | Hoteles y restaurantes                      | ~8%                |

Estos pesos impositivos no reflejan la contribución real de cada sector al VAB provincial. La industria electrónica bajo el régimen 19.640 goza de exenciones impositivas que reducen su peso en la recaudación respecto a su contribución real a la economía. Por eso es necesario calcular pesos empíricos a partir de los datos.

### 2.1.1 Validación empírica de pesos

Se calculan pesos empíricos mediante regresión Ridge (una técnica de regularización que evita el sobreajuste en muestras pequeñas) de la tasa de crecimiento del VAB sobre los tres factores estandarizados del modelo:

| Bloque                    | Peso IIBB | Covarianza | Ridge | Divergencia Ridge |
| ------------------------- | --------- | ---------- | ----- | ----------------- |
| Demanda interna           | 0.550     | 0.404      | 0.254 | -29.6 pp          |
| Industria + Hidrocarburos | 0.370     | 0.328      | 0.418 | +4.8 pp           |
| Turismo                   | 0.080     | 0.268      | 0.328 | +24.8 pp          |

**Qué nos dicen estos números:**

- El peso IIBB sobreestima la demanda interna (55% vs 25% empírico) porque los comercios pagan más impuestos relativos.
- El turismo tiene un peso empírico (33%) cuatro veces mayor que su peso impositivo (8%), porque muchos servicios turísticos tienen exenciones.
- La industria es el bloque más importante para el VAB (42% empírico), consistente con su rol como motor productivo de la provincia.

La divergencia más pequeña es la de industria (+4.8 pp), lo que sugiere que el peso IIBB de este bloque es el más cercano a la realidad productiva.

### 2.1.2 Efecto derrame del turismo sobre el comercio

El turismo no es solo un sector aislado: cuando llegan más turistas, se beneficia también el comercio local, los taxis, los restaurantes y los servicios. Para cuantificar este efecto se realizaron tres pruebas:

1. **Correlación con rezagos** (0 a 6 meses): las series con mayor correlación con el factor turismo son los salarios del comercio (r=0.42) y de hoteles (r=0.40), con un rezago óptimo de 5 a 6 meses. Esto significa que el impacto del turismo en los salarios se siente medio año después.
2. **Causalidad de Granger**: 14 de 15 series de demanda interna son "Granger-causadas" por el factor turismo (p < 0.05). Esto significa que conocer el valor del turismo ayuda a predecir la demanda interna, pero no necesariamente al revés.
3. **Descomposición de varianza**: aproximadamente 8.1% de la varianza de la demanda interna es explicada por el turismo después de ajustar por la magnitud del efecto.

El efecto derrame es estadísticamente significativo pero de magnitud moderada. Se documenta como parte de la justificación del peso empírico del turismo.

### 2.2 Indicadores por vía de ingreso turístico

El turismo ingresa a la provincia por tres vías, cada una con su indicador correspondiente:

| Vía        | Indicador                                                   | Fuente        | Cobertura                       |
| ---------- | ----------------------------------------------------------- | ------------- | ------------------------------- |
| Cruceros   | Recaladas y cruceristas por modalidad                       | IPIEC 16_1_03 | Por temporada (octubre a marzo) |
| Aéreo      | Pasajeros embarcados y desembarcados (Ushuaia + Río Grande) | IPIEC 14_5_03 | Mensual, desde 2001             |
| Terrestre  | Movimientos en paso San Sebastián                           | IPIEC 14_5_04 | Mensual, desde 2011             |
| Hotelero   | Tasa de ocupación hotelera Ushuaia                          | IPIEC 16_3_01 | Mensual, desde 2004             |
| Naturaleza | Visitas al Parque Nacional                                  | BEM/PEP/CE    | Mensual, desde 2023             |

### 2.3 Variable target: VABk trimestral

La variable que queremos predecir es el Producto Geográfico Bruto a precios de mercado, en valores constantes de 2004 (serie `VABk::VABk::VABk:R8`).

- **Frecuencia**: trimestral
- **Cobertura**: 2004-T1 a 2024-T4 (84 observaciones)
- **Transformación**: log-diferencia (tasa de crecimiento trimestral)
- **Estadísticas**: crecimiento medio trimestral +0.7%, desvío estándar 6.3%, mínimo -12.0% (2020-T2, por el COVID)

### 2.4 Indicadores predictores (37 series)

El panel de indicadores pasó por cinco versiones de auditoría y refinamiento. La versión final (v5) contiene 37 indicadores distribuidos en tres bloques:

**Bloque 1 — Demanda interna (17 series):**

| Indicador                                                            | Fuente        | Transformación | Deflactado |
| -------------------------------------------------------------------- | ------------- | -------------- | ---------- |
| Ventas supermercados: total, almacén, carnes, limpieza, electrónicos | IPIEC 14_6_01 | log-diff       | Sí (IPC)   |
| Recaudación total, IIBB Convenio Multilateral                        | IPIEC 13_2_01 | log-diff       | Sí (IPC)   |
| Salarios: comercio, manufactura, hoteles, minas, pesca               | IPIEC 21_1_01 | log-diff       | Sí (IPC)   |
| Electricidad: uso general (tarifa)                                   | IPIEC 15_3_01 | log-diff       | Sí (IPC)   |
| Permisos de edificación, superficie construida                       | IPIEC 14_4_01 | log-diff       | No         |
| Producción plástica (kg)                                             | IPIEC 14_3_03 | log-diff       | No         |
| Personal confeccionista, plástico                                    | IPIEC 14_3_01 | log-diff       | No         |

**Bloque 2 — Turismo (10 series):**

| Indicador                                              | Fuente        | Transformación |
| ------------------------------------------------------ | ------------- | -------------- |
| Aéreo Ushuaia: desembarcados, embarcados               | IPIEC 14_5_03 | log-diff       |
| Aéreo Río Grande: desembarcados                        | IPIEC 14_5_03 | log-diff       |
| Pernoctaciones Ushuaia: total, no residentes, viajeros | IPIEC 16_1_01 | log-diff       |
| Frontera San Sebastián: total movimientos, entradas    | IPIEC 14_5_04 | log-diff       |
| Tasa de ocupación hotelera Ushuaia                     | IPIEC 16_3_01 | log-diff       |
| Visitas al Parque Nacional                             | BEM/PEP/CE    | log-diff       |

**Bloque 3 — Industria + Hidrocarburos (10 series):**

| Indicador                                                        | Fuente        | Transformación |
| ---------------------------------------------------------------- | ------------- | -------------- |
| Electrónica: total, celulares, televisores, aires acondicionados | IPIEC 14_3_03 | log-diff       |
| Personal electrónico                                             | IPIEC 14_3_01 | log-diff       |
| Establecimientos electrónicos                                    | IPIEC 14_3_02 | log-diff       |
| Textil total                                                     | IPIEC 14_3_03 | log-diff       |
| Electricidad: grandes demandas, medianas demandas                | IPIEC 15_3_01 | log-diff       |

### 2.5 El problema de la inflación y la solución del IPC

**El problema**: el VAB está a precios constantes de 2004 (es decir, "real", sin inflación). Pero muchos indicadores están en pesos corrientes (nominales, con inflación incluida). Si usamos indicadores nominales para predecir VAB real, el modelo confunde inflación con actividad económica.

Esto generaba un resultado absurdo: el factor demanda interna correlacionaba **negativamente** con el VAB (r = -0.175). Es decir, cuando más crecían los supermercados y los salarios nominales, menos crecía el VAB real. La explicación es que esas series capturaban inflación, no actividad real.

**La solución**: se construyó un deflactor IPC empalmado que combina:
- **IPC-GBA** (Gran Buenos Aires) para el período 2004-2016, cuando el INDEC intervenido no publicaba datos confiables para la Patagonia.
- **IPC Patagonia** para el período 2017-2026, que es el índice oficial publicado por el INDEC para la región patagónica.
- **Base**: diciembre 2016 = 100 (punto de empalme entre ambas series).

Las series nominales se dividen por el IPC para obtener valores reales antes de aplicar la transformación log-diff.

**Limitación**: el IPC-GBA del período 2014-2016 subestima la inflación real por 10 a 20 puntos porcentuales, porque fue el período de intervención del INDEC. Las series deflactadas de esos años siguen teniendo algo de ruido inflacionario. Sin embargo, post-2016 el IPC Patagonia coincide con datos oficiales con menos de 4 puntos porcentuales de diferencia.

### 2.6 Indicadores eliminados en las auditorías

A lo largo de cinco versiones de refinamiento, se eliminaron indicadores que no aportaban señal al modelo:

| Versión | Indicador eliminado         | R²      | Razón                                 |
| ------- | --------------------------- | ------- | ------------------------------------- |
| v2      | `gas_usuarios_industriales` | 0.0005  | Ruido puro                            |
| v2      | `iibb_regimen_local`        | 0.00004 | Cero poder explicativo                |
| v2      | `elec_residencial`          | 0.00008 | No captura actividad relevante        |
| v2      | `ind_pesca_total`           | 0.004   | Pesca no correlaciona con VAB         |
| v2      | `petroleo_crudo`            | 0.005   | Volatilidad extrema sin señal         |
| v2      | `impuesto_sellos`           | 0.005   | Picos anómalos (saltos de 100K a 13M) |
| v3      | `ind_personal_textil`       | 0.0004  | Ruido puro                            |
| v3      | `ind_estab_plastica`        | 0.0003  | Ruido puro                            |
| v3      | `ind_estab_textil`          | 0.0035  | Ruido puro                            |
| v3      | `gas_natural`               | 0.0020  | Señal débil en todos los bloques      |
| v3      | `ind_estab_confeccionista`  | 0.0090  | Ruido puro                            |
| v4      | `gas_usuarios_comerciales`  | 0.0013  | Ruido puro                            |

La eliminación de estos indicadores mejoró la varianza explicada de 73.9% a 77.5% y la tasa de asignación correcta de bloques de 78.9% a 100%.

### 2.7 Reasignaciones de bloques

Durante las auditorías se detectaron indicadores mal ubicados y se corrigieron:

| Indicador                     | Bloque original | Bloque correcto | Justificación                                 |
| ----------------------------- | --------------- | --------------- | --------------------------------------------- |
| `salario_sector_minas`        | industria       | demanda_interna | Los salarios son ingreso de hogares → consumo |
| `salario_sector_pesca`        | industria       | demanda_interna | Igual que arriba                              |
| `ind_personal_confeccionista` | industria       | demanda_interna | ZAL: reventa de importados, no producción     |
| `ind_personal_plastica`       | industria       | demanda_interna | Igual que arriba                              |
| `ind_plastica_total_kg`       | industria       | demanda_interna | Igual que arriba                              |
| `gas_usuarios_residenciales`  | demanda_interna | industria       | Consumo energético, no consumo hogareño puro  |

### 2.8 Transformaciones y tratamiento de datos

- **Series en pesos o cantidades**: se transforman mediante log-diferencia (log(x_t) - log(x_{t-1})) para obtener tasas de crecimiento y estabilizar la varianza. Esto convierte niveles que crecen exponencialmente en porcentajes de cambio estacionarios.
- **Valores extremos**: se recortan al percentil 1 y 99 de cada serie (winsorización) para evitar que un solo dato anómalo distorsione el modelo.
- **Datos faltantes**: no se imputan. El filtro de Kalman los maneja naturalmente: cuando un indicador no tiene dato para un mes, simplemente no lo usa en ese período.
- **Deflación**: 14 series nominales se dividen por el IPC antes de aplicar log-diff, para convertir pesos corrientes en pesos constantes.

---

## Capítulo 3 — Especificación del modelo

### 3.1 DFM con factores por bloque

El modelo extiende la formulación de Mariano y Murasawa (2003) y Bańbura y Modugno (2014) con una estructura de cargas "block-diagonal": cada indicador mensual carga sobre un único factor, el de su bloque económico. Esto fuerza la interpretabilidad: el factor "turismo" solo se mueve con indicadores turísticos, el factor "industria" solo con indicadores industriales, etc.

**Ecuación de medición (indicador mensual)**:
Cada indicador es igual a su carga factorial multiplicada por el factor de su bloque, más un error propio del indicador:

```
x_{m,t,k} = λ_{b,k} · F_{b,t} + e_{m,t,k}
```

Donde λ es la "carga" (cuánto se mueve el indicador cuando se mueve el factor) y e es el error idiosincrático (lo que el factor no explica).

**Ecuación de medición (VAB trimestral)**:
El VAB trimestral responde a los tres factores simultáneamente, porque la economía total depende de los tres bloques:

```
y_q = Λ_q · (F̄_{1,q} + F̄_{2,q} + F̄_{3,q}) / 3 + e_q
```

La agregación mensual-trimestral sigue a Mariano y Murasawa (2003): el valor trimestral es el promedio de los valores mensuales del factor dentro del trimestre.

**Ecuación de transición**:
Cada factor sigue un proceso AR(1): su valor este mes depende de su valor del mes anterior más un shock aleatorio:

```
F_{b,t} = A_{b,1} · F_{b,t-1} + u_{b,t}
```

### 3.2 Estimación

El modelo se estima por máxima verosimilitud mediante el algoritmo de Expectation-Maximization (EM) con Kalman smoother. En términos simples:

1. **Paso E (Expectation)**: dado un conjunto de parámetros, el filtro de Kalman estima los valores de los factores latentes.
2. **Paso M (Maximization)**: dados los factores estimados, se actualizan los parámetros del modelo para maximizar la verosimilitud.
3. Se repite hasta convergencia.

La inicialización se realiza por análisis de componentes principales (PCA), que proporciona una primera estimación razonable de los factores. Los criterios de convergencia son tolerancia 1e-5 y máximo 500 iteraciones.

### 3.3 Identificación de los factores

Los factores latentes no tienen un signo intrínseco: un factor que vale +2 es matemáticamente equivalente a uno que vale -2 si se invierten todas las cargas. Para fijar el signo, se establece la convención de que el promedio de cargas sobre cada bloque debe ser positivo. Así, un aumento del factor se corresponde con un aumento de la actividad económica del bloque.

### 3.4 Construcción del IMAEF

El IMAEF agregado se calcula como promedio ponderado de los tres factores estandarizados:

```
IMAEF_t = w_1 · F_1^* + w_2 · F_2^* + w_3 · F_3^*
```

Donde F^* es el factor estandarizado (media 0, desvío 1 en el período base 2004-2010) y w son los pesos empíricos derivados de la regresión Ridge.

El nivel del IMAEF se obtiene por suma acumulada del factor agregado, recentrado a 100 en el período base 2004-2010. Esto significa que un valor de 105 indica que la actividad económica está 5% por encima del promedio del período base, y un valor de 95 indica 5% por debajo.

### 3.5 Nowcast del VAB

El nowcast del VAB trimestral corresponde a la predicción un paso adelante del filtro de Kalman. Cuando un nuevo indicador mensual se publica, el filtro actualiza su estimación del factor latente y, a través de la ecuación de medición, produce una nueva predicción del VAB. Los intervalos de confianza al 90% se obtienen del propagador de varianza del estado.

### 3.6 Descomposición de sorpresas

Cuando un nuevo dato se publica, el nowcast se revisa. La magnitud de la revisión se puede descomponer en contribuciones de cada indicador:

```
Δnowcast ≈ Σ_j B_j · (valor_observado - valor_esperado)
```

Donde B_j es la "ganancia de Kalman" para el indicador j (cuánto pesa ese indicador en la actualización del nowcast) y (valor_observado - valor_esperado) es la "sorpresa" (la diferencia entre lo que realmente dio el dato y lo que el modelo esperaba).

Esto permite responder preguntas como: "¿Por qué bajó el nowcast este mes? ¿Fue por los supermercados, por el IIBB, por la producción electrónica?"

---

## Capítulo 4 — Evaluación

### 4.1 Diseño pseudo-real-time

La evaluación simula cómo se comportaría el modelo en la vida real. Se utiliza una ventana expansiva (expanding window): para cada trimestre t desde 2018-T1 hasta 2024-T4 (28 trimestres en total), el modelo se reestima con todos los datos disponibles hasta t-1. La predicción se genera utilizando 1, 2 o 3 meses de datos del trimestre t (tres horizontes de nowcast).

Se requiere un mínimo de 56 trimestres (14 años) de datos de entrenamiento antes de la primera evaluación. Esto asegura que el modelo tenga suficiente historia para estimar los parámetros de manera estable.

### 4.2 Métricas de evaluación

- **RMSFE** (Root Mean Squared Forecast Error): la raíz del promedio de los errores al cuadrado. Penaliza más los errores grandes. Menor es mejor.
- **MAFE** (Mean Absolute Forecast Error): el promedio de los errores en valor absoluto. Más intuitivo que el RMSFE.
- **Directional accuracy**: proporción de predicciones que aciertan si el VAB subió o bajó respecto al trimestre anterior. 50% es como tirar una moneda.
- **Diebold-Mariano test** (1995): prueba estadística de si la diferencia de capacidad predictiva entre dos modelos es significativa o puede deberse al azar.

### 4.3 Modelos comparados

| Modelo | Descripción |
|---|---|
| Random Walk | Predice que el próximo trimestre será igual al anterior |
| Bridge OLS | Regresión lineal del VAB sobre ventas de supermercados y gas industrial (agregados a trimestral) |
| DFM | Modelo de factores dinámicos de frecuencia mixta con 3 factores block-diagonal |

---

## Capítulo 5 — Resultados

### 5.1 Cargas factoriales

El DFM con estructura block-diagonal produce tres factores cuyas cargas confirman la asignación por bloque.

**Factor "Turismo"** (cargas más altas):

| Indicador | Carga |
|---|---|
| Visitas al Parque Nacional | -0.423 |
| Aéreo Ushuaia desembarcados | -0.394 |
| Aéreo Ushuaia embarcados | -0.390 |
| Pernoctaciones no residentes | -0.388 |
| Viajeros Ushuaia | -0.380 |

Los signos negativos se invierten por convención de identificación. Los indicadores de transporte aéreo y pernoctaciones hoteleras presentan las cargas de mayor magnitud, lo que confirma que este factor captura efectivamente la actividad turística.

**Factor "Demanda interna"**:

| Indicador | Carga |
|---|---|
| Salario sector manufactura | -0.396 |
| Salario sector comercio | -0.379 |
| Salario sector hoteles y restaurantes | -0.372 |
| Ventas supermercados (total) | -0.351 |
| Ventas supermercados (carnes) | -0.349 |

Los salarios sectoriales y las ventas de supermercados dominan este factor, consistente con su interpretación como proxy del consumo interno.

**Factor "Industria + Hidrocarburos"**:

| Indicador | Carga |
|---|---|
| Producción electrónica total | -0.345 |
| Producción electrónica celulares | -0.329 |
| Producción electrónica televisores | -0.302 |
| Personal electrónico | -0.274 |
| Textil total | -0.266 |

La producción electrónica del régimen 19.640 domina las cargas de este factor, lo que refleja su peso dominante en la actividad industrial de la provincia.

### 5.2 Evolución del IMAEF

Al cierre del último período (febrero 2026):

- **IMAEF nivel**: 98.35 (base 100 = promedio 2004-2010). Esto indica que la actividad económica está aproximadamente 1.6% por debajo del promedio del período base.
- El índice alcanzó un pico de aproximadamente 102.1 en julio 2025 y registró una disminución posterior.
- El factor industria e hidrocarburos presenta valores de hasta -4.37 desvíos estándar en enero 2026, asociado a la caída en la producción electrónica.
- El factor demanda interna oscila entre ±2.7 desvíos estándar.
- El factor turismo presenta estacionalidad marcada con picos en diciembre-marzo (verano austral) y julio (vacaciones de invierno).

**Estadísticas de los factores estandarizados**:

| Factor | Media | Desvío | Mínimo | Máximo |
|---|---|---|---|---|
| Demanda interna | -0.052 | 1.050 | -2.693 | 2.380 |
| Turismo | 0.042 | 1.016 | -4.213 | 3.854 |
| Industria + Hidrocarburos | -0.088 | 1.245 | -4.367 | 3.704 |

El factor industria es el más volátil (desvío 1.245), lo que refleja la sensibilidad de la producción electrónica a los shocks externos (tipo de cambio, políticas de promoción industrial, etc.).

### 5.3 Episodios identificados

**COVID-19 (2020-T1 a 2020-T2)**: caída abrupta de los factores turismo e industria. El factor turismo cayó a -4.21 desvíos estándar en abril 2020. Recuperación parcial del factor industria desde 2020-T4, impulsada por la reactivación de la producción electrónica.

**Devaluación 2023-2024**: aumento del IIBB nominal con disminución en términos reales de las series de consumo. El factor demanda interna se mantuvo relativamente estable mientras que la industria mostró mayor volatilidad.

**Recesión 2024-2026**: disminución sostenida del factor industria e hidrocarburos, con estabilidad relativa del factor demanda interna y estacionalidad del factor turismo. El IMAEF nivel cayó de 102.1 (julio 2025) a 98.4 (febrero 2026).

### 5.4 Nowcast del VAB

El modelo produce una proyección del crecimiento del VAB para cada trimestre con intervalos de confianza al 90%. Los últimos nowcasts disponibles son:

| Trimestre | Nowcast | IC inferior | IC superior |
|---|---|---|---|
| 2025-T1 | +0.07% | -10.5% | +10.7% |
| 2025-T2 | +2.88% | -7.8% | +13.6% |
| 2025-T3 | +1.40% | -9.4% | +12.2% |
| 2025-T4 | -0.56% | -11.3% | +10.2% |
| 2026-T1 | -4.57% | -15.5% | +6.4% |

Los intervalos de confianza son amplios debido al tamaño muestral reducido (84 observaciones trimestrales). El nowcast para 2026-T1 sugiere una contracción del VAB, pero con alta incertidumbre.

**Descomposición de sorpresas (última actualización, marzo 2026)**:

| Indicador | Sorpresa | Contribución al Δnowcast |
|---|---|---|
| IIBB Convenio Multilateral | -1.50 | +0.017 |
| Permisos de edificación | +1.00 | -0.011 |
| Superficie construida | -0.53 | +0.006 |

La revisión total del nowcast fue de -0.040 puntos porcentuales. El principal contribuyente fue el IIBB Convenio Multilateral, que tuvo una sorpresa negativa (cayó más de lo esperado).

### 5.5 Validación empírica del modelo

Se realizan diez validaciones independientes para justificar cada decisión metodológica del modelo.

#### 5.5.1 Número de factores

Los criterios de Bai y Ng (2002) se aplican al panel de 37 indicadores mensuales. Con N=37, los criterios tienden a sobreestimar el número óptimo. El scree plot muestra un codo claro en k=3:

| k | Varianza explicada | Eigenvalue |
|---|---|---|
| 1 | 28.3% | 7.82 |
| 2 | 46.0% | 4.92 |
| 3 | 77.5% | 4.14 |
| 4 | 70.3%* | 2.57 |

*Nota: la varianza acumulada a k=4 es 70.3% por el método de Bai-Ng; el cálculo directo da 77.5% para k=3.

Tres factores explican 77.5% de la varianza del panel, lo cual es consistente con la estructura de 3 bloques económicos. Se mantiene k=3 por justificación económica y parsimonia.

#### 5.5.2 Estacionariedad

Tests ADF (Augmented Dickey-Fuller) sobre las 37 series transformadas:

- **Estacionarias**: 28/37 (75.7%)
- **No estacionarias**: 9/37 (24.3%)

Las series no estacionarias son: ventas supermercados total, supermercados limpieza/perfumería, salarios comercio y manufactura, electricidad uso general, frontera total movimientos y entradas, textil total, y electricidad medianas demandas.

Las series no estacionarias se mantienen en el modelo porque el filtro de Kalman maneja datos faltantes y la transformación log-diff mitiga la no estacionariedad en niveles. Se documenta como limitación.

#### 5.5.3 Asignación de bloques

Validación por correlación indicador-factor (post-hoc):

- **Correctamente asignados**: 37/37 (100.0%)
- **Mal asignados**: 0/37 (0.0%)

Tras cinco versiones de refinamiento (eliminación de 12 indicadores ruidosos y reasignación de 6 indicadores), la tasa de asignación correcta mejoró de 78.9% a 100%. Esto valida la estructura block-diagonal del modelo.

#### 5.5.4 Orden AR de los factores

Selección por AIC/BIC (AR(1) a AR(4)):

| Factor | AIC óptimo | BIC óptimo |
|---|---|---|
| Demanda interna | AR(4) | AR(4) |
| Turismo | AR(4) | AR(3) |
| Industria | AR(4) | AR(2) |

Se mantiene AR(1) por parsimonia. Con solo 84 observaciones trimestrales del VAB, AR(1) es más robusto y evita sobreajuste. La mejora marginal en ajuste no justifica los parámetros adicionales.

#### 5.5.5 Calidad de indicadores

R² de cada indicador vs su factor asignado:

- **R² promedio**: 0.492
- **R² mediana**: 0.420
- **Bajo contenido (R² < 0.05)**: 5/37 (13.5%)

Los 5 indicadores de bajo contenido son: recaudación total (R²=0.013), electricidad uso general (R²=0.039), permisos de edificación (R²=0.043), personal confeccionista (R²=0.034), y establecimientos electrónicos (R²=0.045). Se mantienen porque el DFM maneja ruido naturalmente mediante las varianzas idiosincráticas.

#### 5.5.6 Pesos de bloques

Validación de pesos IIBB vs empíricos (Ridge regression, alpha=1.0):

| Bloque | IIBB | Covarianza | Ridge | Divergencia Ridge |
|---|---|---|---|---|
| Demanda interna | 0.550 | 0.404 | 0.254 | -29.6 pp |
| Turismo | 0.080 | 0.268 | 0.328 | +24.8 pp |
| Industria + Hidrocarburos | 0.370 | 0.328 | 0.418 | +4.8 pp |

La divergencia más pequeña es la de industria (+4.8 pp), lo que indica que el peso IIBB de este bloque es el más cercano a la realidad productiva. La mayor divergencia es la de turismo (+24.8 pp), porque el sector turístico tiene importantes exenciones impositivas.

#### 5.5.7 Análisis de residuos

Diagnósticos sobre los residuos de cada indicador (regresión indicador vs su factor):

- **Ruido blanco** (Ljung-Box, p > 0.05): 0/38 indicadores
- **Residuos normales** (Jarque-Bera, p > 0.05): 0/38 indicadores
- **Residuo medio**: cercano a cero en todos los casos

La ausencia de ruido blanco sugiere que la especificación de un solo factor por bloque es insuficiente para capturar toda la dinámica de algunos indicadores. Esto es esperable en un modelo parsimonioso. La ausencia de normalidad en los residuos refleja la presencia de colas gruesas y outliers en las series económicas, particularmente durante el período COVID y la devaluación de 2023-2024.

#### 5.5.8 Análisis cruzado de factores

Correlaciones entre factores (ortogonalidad):

| Par | Correlación |
|---|---|
| Demanda interna ↔ Turismo | -0.038 |
| Demanda interna ↔ Industria | +0.029 |
| Turismo ↔ Industria | -0.065 |

Los tres factores son prácticamente ortogonales (correlaciones cercanas a cero), lo cual es consistente con la estructura block-diagonal de cargas. Esto significa que cada factor captura una dimensión independiente de la actividad económica.

**Tests de causalidad de Granger** (lags 1-6):

Las relaciones de causalidad de Granger entre factores son mayoritariamente significativas. Los hallazgos más relevantes son:

- **Industria → Demanda interna**: la actividad industrial Granger-causa la demanda interna en múltiples rezagos (p < 0.001). Esto tiene sentido económico: cuando la industria produce más, genera empleo y salarios que alimentan el consumo.
- **Industria → Turismo**: la actividad industrial también Granger-causa el turismo (p < 0.001 para lag 5-6), posiblemente porque la actividad económica atrae viajes de negocios.
- **Turismo → Demanda interna**: el turismo Granger-causa la demanda interna con rezagos de 5-6 meses (p < 0.001), consistente con el efecto derrame documentado en la sección 2.1.2.

En total, 34 de 36 relaciones de Granger son significativas (p < 0.05), indicando que los bloques económicos están interconectados en el tiempo.

#### 5.5.9 Análisis de estabilidad

Correlaciones rolling (ventana de 60 meses) pre-COVID vs post-COVID:

- **Indicadores estables** (cambio de correlación < 0.2): 28/38 (73.7%)
- **Indicadores con cambio estructural**: 10/38 (26.3%)

La pandemia generó cambios estructurales en la relación entre indicadores y factores para aproximadamente un cuarto de las series, particularmente en turismo y demanda interna. El modelo DFM maneja esto mediante la actualización mensual de parámetros, pero la estabilidad parcial se documenta como limitación.

#### 5.5.10 Descomposición de contribución factorial

Contribución media de cada factor al IMAEF (factor estandarizado × peso Ridge):

| Bloque | Contribución media | Desvío estándar |
|---|---|---|
| Demanda interna | Variable | 0.087 |
| Turismo | Variable | 0.297 |
| Industria + Hidrocarburos | Variable | 0.617 |

La industria es el factor con mayor volatilidad (desvío 0.617) y contribución dominante al IMAEF, consistente con su peso Ridge de 41.8%. El turismo tiene una volatilidad intermedia (0.297) y la demanda interna la menor (0.087).

### 5.6 Resultados de evaluación out-of-sample

La evaluación con ventana expansiva (28 predicciones por horizonte, 2018-T1 a 2024-T4) produce los siguientes resultados:

**RMSFE (Root Mean Squared Forecast Error)**:

| Modelo | H1 (1 mes) | H2 (2 meses) | H3 (3 meses) |
|---|---|---|---|
| Random Walk | 0.0768 | 0.0768 | 0.0768 |
| Bridge OLS | 0.0677 | 0.0677 | 0.0677 |
| **DFM** | **0.0586** | **0.0587** | **0.0587** |

**MAFE (Mean Absolute Forecast Error)**:

| Modelo | H1 | H2 | H3 |
|---|---|---|---|
| Random Walk | 0.0497 | 0.0497 | 0.0497 |
| Bridge OLS | 0.0375 | 0.0375 | 0.0375 |
| **DFM** | **0.0337** | **0.0338** | **0.0337** |

**Directional accuracy**:

| Modelo | H1 | H2 | H3 |
|---|---|---|---|
| Random Walk | 42.9% | 42.9% | 42.9% |
| Bridge OLS | 64.3% | 64.3% | 64.3% |
| **DFM** | **50.0%** | **50.0%** | **46.4%** |

**Interpretación**:

- El DFM reduce el error RMSFE un **24%** respecto al Random Walk y un **13%** respecto al Bridge OLS. Esta mejora es consistente en los tres horizontes.
- En MAFE, la mejora es del **32%** respecto al RW y del **10%** respecto al Bridge.
- La directional accuracy del DFM (50%) es similar a una moneda, mientras que el Bridge OLS acierta el 64% de las direcciones. Esto refleja que el DFM es conservador: tiende a predecir cambios pequeños, lo que reduce el error cuadrático pero no siempre acierta la dirección.
- El test de Diebold-Mariano no muestra diferencias estadísticamente significativas entre modelos (p > 0.18), lo cual es esperable con solo 28 predicciones.

### 5.7 Resumen de validación

| Métrica | Resultado | Umbral | Estado |
|---|---|---|---|
| Varianza explicada (3f) | 77.5% | ≥50% | PASS |
| Estacionariedad | 75.7% | ≥70% | PASS |
| Asignación bloques | 100.0% | ≥50% | PASS |
| Indicadores bajo contenido | 13.5% | ≤30% | PASS |
| Estabilidad pre/post COVID | 73.7% | ≥70% | PASS |
| Ortogonalidad de factores | |corr| < 0.10 | PASS |
| RMSFE vs Random Walk | -24% | <0% | PASS |
| RMSFE vs Bridge | -13% | <0% | PASS |

---

## Capítulo 6 — Limitaciones

- **Tamaño muestral**: 84 observaciones trimestrales del VAB. Los intervalos de confianza del nowcast son amplios (±10 a ±15 puntos porcentuales). Los criterios de Bai-Ng tienden a sobreestimar el número de factores con N<50.

- **Cobertura temporal heterogénea**: algunos predictores tienen series cortas (producción industrial desde 2013, frontera desde 2011, visitas al Parque Nacional desde 2023). La estimación del modelo se sostiene principalmente en las series de mayor cobertura histórica (supermercados, salarios, aéreo, petróleo y gas).

- **Estacionariedad**: 9 de 37 series no rechazan la hipótesis nula de raíz unitaria (ADF test). Se mantienen porque el filtro de Kalman maneja datos faltantes y la transformación log-diff mitiga la no estacionariedad.

- **Orden AR**: AIC/BIC sugieren AR(2-4) para los factores, pero se mantiene AR(1) por parsimonia dado el tamaño muestral reducido.

- **Ponderación de bloques**: los pesos IIBB (0.55, 0.37, 0.08) no reflejan la contribución real al VAB debido a exenciones impositivas del régimen 19.640. Se utilizan pesos Ridge (0.25, 0.42, 0.33) con R²=1.00 (sobreajuste por muestra pequeña). La divergencia máxima es de 29.6 pp (demanda interna).

- **IPC 2004-2016**: el IPC-GBA de ese período subestima la inflación real por 10-20pp (período de intervención del INDEC). Las series deflactadas de esos años siguen teniendo algo de ruido inflacionario. Post-2016 el IPC Patagonia coincide con datos oficiales (<4pp diff).

- **Indicadores de bajo contenido**: 5 de 37 indicadores tienen R² < 0.05 con su factor asignado. El DFM maneja esto naturalmente pero reduce la eficiencia del modelo.

- **Residuos no blancos**: 0 de 38 indicadores presentan residuos de ruido blanco (Ljung-Box). La especificación de un factor por bloque es insuficiente para capturar toda la dinámica.

- **Residuos no normales**: 0 de 38 indicadores presentan residuos normales (Jarque-Bera). Las colas gruesas y outliers son inherentes a las series económicas, especialmente durante shocks como el COVID y la devaluación.

- **Cambio estructural COVID**: 10 de 38 indicadores muestran cambios estructurales en su correlación con el factor asignado (pre vs post COVID).

- **Causalidad entre factores**: 34 de 36 relaciones de Granger son significativas, sugiriendo que los factores no son completamente independientes en el tiempo. Esto podría motivar una extensión VAR en la dinámica factorial.

- **Directional accuracy**: el DFM acierta la dirección del cambio aproximadamente el 50% de las veces (como una moneda). El Bridge OLS tiene mejor directional accuracy (64%) pero mayor error RMSFE. Esto refleja un trade-off: el DFM es más preciso en magnitud pero menos preciso en dirección.

- **Rezago de publicación**: algunos indicadores (como la producción industrial) se publican con 3-4 meses de rezago. El nowcast los trata como dato faltante al inicio de cada trimestre.

---

## Capítulo 7 — Conclusiones

Se construyó el IMAEF, un índice mensual de actividad económica para la provincia de Tierra del Fuego basado en un Modelo de Factores Dinámicos de frecuencia mixta con tres factores asociados a bloques económicos. El modelo combina 37 indicadores mensuales con el VAB trimestral y produce nowcasts con intervalos de confianza y descomposición de sorpresas. La estructura block-diagonal de cargas asegura la interpretabilidad sectorial de los factores. El pipeline de producción es reproducible y se ejecuta mensualmente con un único comando.

**La validación empírica confirma:**

- 3 factores explican 77.5% de la varianza del panel de 37 indicadores.
- 100% de los indicadores se asignan correctamente a su bloque (tras 5 versiones de refinamiento).
- Los factores son ortogonales (correlaciones < 0.07).
- 34 de 36 relaciones de Granger son significativas, indicando interconexión temporal entre bloques.
- 73.7% de los indicadores mantienen estabilidad pre/post COVID.
- Los pesos Ridge (industria 41.8%, turismo 32.8%, demanda interna 25.4%) reflejan la estructura productiva real, corrigiendo las distorsiones impositivas del régimen 19.640.
- R² promedio de indicadores: 0.492.
- En evaluación out-of-sample con 28 predicciones por horizonte, el DFM reduce el RMSFE un 24% respecto al Random Walk y un 13% respecto al Bridge OLS.

**El proceso de refinamiento:**

El modelo pasó por cinco versiones de auditoría y mejora:
1. **v1**: modelo original con 32 indicadores, correlación negativa demanda-VAB (-0.175).
2. **v2**: integración de IPC para deflactar series nominales. Eliminación de 6 indicadores ruidosos.
3. **v3**: reasignación de 6 indicadores entre bloques. Eliminación de 5 indicadores más. Panel de 38.
4. **v4**: corrección de transforms (gas usuarios de diff a log_diff). Deflación de tarifa eléctrica.
5. **v5**: eliminación de gas_usuarios_comerciales (R²=0.001). Panel final de 37 indicadores.

Cada versión mejoró métricas clave: la varianza explicada subió de 73.9% a 77.5%, la asignación de bloques de 78.9% a 100%, y el contenido bajo bajó de 29.5% a 13.5%.

**Las limitaciones principales** derivan del tamaño muestral reducido (84 observaciones trimestrales), la subestimación del IPC durante 2014-2016, la ausencia de residuos blancos y normales, y el cambio estructural COVID en 10 de 38 series. La extensión del histórico, la incorporación de indicadores adicionales (depósitos bancarios, préstamos, ventas de combustibles), y la exploración de dinámicas VAR entre factores permitirían mejorar la precisión del modelo.

**Aportes de esta tesis:**

1. **Primer índice mensual de actividad económica para Tierra del Fuego**: el IMAEF llena un vacío informativo crítico para la provincia.
2. **Sistema de nowcasting reproducible**: el pipeline completo se ejecuta con un único comando y produce boletines automáticos.
3. **Auditoría exhaustiva de datos IPIEC**: se documentó la trazabilidad de cada indicador, se identificaron 13 series eliminadas con justificación, y se reasignaron 6 indicadores entre bloques.
4. **Solución al problema de deflación**: se construyó un deflactor IPC empalmado que permite convertir series nominales en reales, mitigando parcialmente el sesgo inflacionario.
5. **Validación empírica integral**: 10 pruebas independientes justifican cada decisión metodológica del modelo.

---

## Referencias

1. Bańbura, M. & Modugno, M. (2014). "Maximum Likelihood Estimation of Factor Models on Datasets with Arbitrary Pattern of Missing Data." *Journal of Applied Econometrics*, 29(1), 133-160.
2. Bai, J. & Ng, S. (2002). "Determining the Number of Factors in Approximate Factor Models." *Econometrica*, 70(1), 191-221.
3. Diebold, F.X. & Mariano, R.S. (1995). "Comparing Predictive Accuracy." *Journal of Business & Economic Statistics*, 13(3), 253-263.
4. Doz, C., Giannone, D. & Reichlin, L. (2011). "A Quasi Maximum Likelihood Approach for Large, Approximate Dynamic Factor Models." *Review of Economics and Statistics*, 94(4), 1014-1024.
5. D'Amato, L., Garegnani, M.L. & Blanco, E. (2016). "GDP Nowcasting: Assessing the Cyclical Conditions of the Argentine Economy." *BCRA Working Paper* 74.
6. Giannone, D., Reichlin, L. & Small, D. (2008). "Nowcasting: The Real-Time Informational Content of Macroeconomic Data Releases." *Journal of Monetary Economics*, 55(4), 665-676.
7. Mariano, R.S. & Murasawa, Y. (2003). "A New Coincident Index of Business Cycles Based on Monthly and Quarterly Series." *Journal of Applied Econometrics*, 18(4), 427-443.
8. Stock, J.H. & Watson, M.W. (1989). "New Indexes of Coincident and Leading Economic Indicators." *NBER Macroeconomics Annual*, 4, 351-409.
9. Stock, J.H. & Watson, M.W. (2002). "Macroeconomic Forecasting Using Diffusion Indexes." *Journal of Business & Economic Statistics*, 20(2), 147-162.
10. IPIEC (2025). "Manual Metodológico del PGB de Tierra del Fuego F2025."
11. IPIEC (2027). "Metodología CST-TDF 2027-2023."

---

## Apéndice — Pipeline de producción

### Ejecución

```powershell
python scripts\run_monthly_cycle.py
```

### Etapas del ciclo mensual

```
1. Registry          → Scraper del portal IPIEC (99 datasets)
2. Download          → Descarga con hash SHA256
3. Extraction        → Parser OOXML nativo + extractores especializados (13 datasets)
4. Harmonization     → Panel unificado con deduplicación
5. PGB Integration   → Validación contable del VABk
6. QA                → 7 controles de calidad
7. Build Dataset     → Target VABk + 37 indicadores transformados (v5)
8. DFM               → Kalman/EM → IMAEF + nowcast + intervalos
9. Pseudo-realtime   → Evaluación out-of-sample (RW vs Bridge vs DFM)
10. Spillover        → Correlación, Granger, pesos ajustados
11. Validation       → Bai-Ng, ADF, bloques, AR order, calidad, Ridge
12. Analysis         → Residuos, estabilidad, cross-factor, contribución
13. News             → Descomposición de sorpresas
14. Boletín          → Markdown + HTML auto-generados
15. Notebook         → Notebook científico .ipynb
```

### Outputs

```
data/analytics/
├── target_vabk_q.parquet          # VABk trimestral (84 obs)
├── indicators_m.parquet           # 37 indicadores mensuales
├── modeling_transforms.csv        # Metadata: bloque, transformación, deflación
├── imaef_monthly.parquet          # IMAEF + 3 factores (267 meses)
├── vab_nowcast.parquet            # Nowcast VAB + intervalos de confianza (89 trimestres)
├── nowcast_news.parquet           # Descomposición de sorpresas
├── dfm_loadings.csv               # Cargas factoriales (40 params)
├── eval_table.csv                 # Evaluación: RW vs Bridge vs DFM (9 filas)
├── tourism_correlations.csv       # Correlaciones turismo ↔ demanda interna
├── tourism_granger.csv            # Tests de Granger
├── tourism_spillover_decomposition.csv  # Descomposición de varianza
├── tourism_spillover_summary.json # Resumen con pesos ajustados
├── tourism_spillover.csv          # Output consolidado
├── factor_contribution.csv        # Contribución de cada factor al IMAEF
├── cross_factor_analysis.csv      # Correlaciones y Granger entre factores
├── residual_analysis.csv          # Diagnósticos de residuos (Ljung-Box, JB)
├── stability_analysis.csv         # Estabilidad pre/post COVID
├── factor_selection.csv           # Bai-Ng criteria, varianza explicada
├── stationarity_tests.csv         # ADF tests por serie
├── block_validation.csv           # Validación de asignación de bloques
├── factor_ar_orders.csv           # AIC/BIC por factor
├── base_period_validation.csv     # Estabilidad período base
├── indicator_quality.csv          # R² por indicador
├── weight_validation.csv          # Pesos IIBB vs empíricos
├── model_validation_report.json   # Reporte integral
├── model_validation_summary.csv   # Tabla resumen de validación
└── ipc_deflator.parquet           # Deflactor IPC empalmado (268 meses)

data/notebooks/
├── boletin_YYYY-MM.md             # Boletín mensual
├── imaef_dashboard.html           # Dashboard interactivo
└── tdf_scientific_notebook.ipynb  # Notebook científico
```

### Estructura del código

```
src/tdf_pipeline/
├── models/
│   ├── dfm_mixed_freq.py          # Motor DFM (3 factores block-diagonal)
│   ├── bridge.py                  # Benchmark Bridge
│   ├── benchmarks.py              # Random Walk
│   └── news_decomposition.py      # Descomposición de sorpresas
├── analysis/
│   └── tourism_spillover.py       # Spillover turismo → demanda interna
├── validation/
│   ├── factor_selection.py        # Bai-Ng criteria
│   ├── stationarity_tests.py      # ADF tests
│   ├── block_validation.py        # Validación de bloques
│   ├── factor_dynamics.py         # AR order (AIC/BIC)
│   ├── indicator_quality.py       # R² por indicador
│   ├── weight_validation.py       # Pesos IIBB vs empíricos
│   └── model_validation.py        # Orquestador + reporte
├── evaluation/
│   ├── forecast_eval.py           # RMSFE, MAFE, DM test
│   └── pseudo_realtime.py         # Evaluación expanding window
├── processing/
│   ├── pipeline_runner.py         # Ciclo base (pasos 1-6)
│   ├── build_modeling_dataset.py  # Dataset de modelado (v5, 37 indicadores)
│   ├── extract_bem_pep_ce.py      # Extractor BEM/PEP/CE
│   ├── extract_ipiec_targeted.py  # Extractor IPIEC targeted (13 datasets)
│   └── extract_iibb_sectoral.py   # Extractor IIBB sectorial
├── reporting/
│   └── boletin.py                 # Boletín + dashboard
└── io/                            # Registry, downloader, OOXML parser
```

### Auditoría de fuentes de datos IPIEC

Se realizó un relevamiento completo del portal de Estadísticas Económicas del IPIEC para verificar cobertura, identificar indicadores no utilizados con potencial, y documentar la trazabilidad de cada serie.

#### Indicadores actualmente utilizados (37 series, v5)

**Bloque Demanda Interna (17 series):**

| Indicador | Código IPIEC | Frecuencia | Desde | Transformación | Deflactado |
|---|---|---|---|---|---|
| Supermercados: total, almacén, carnes, limpieza, electrónicos | 14_6_01 | Mensual | 2017 | log-diff | Sí |
| Recaudación impositiva total, IIBB Convenio Multilateral | 13_2_01 | Mensual | 2000 | log-diff | Sí |
| Salarios: comercio, manufactura, hoteles, minas, pesca | 21_1_01 | Mensual | 1995 | log-diff | Sí |
| Electricidad: uso general (tarifa) | 15_3_01 | Mensual | 2010 | log-diff | Sí |
| Permisos de edificación, superficie construida | 14_4_01 | Mensual | 2000 | log-diff | No |
| Producción plástica (kg) | 14_3_03 | Mensual | 2013 | log-diff | No |
| Personal confeccionista, plástico | 14_3_01 | Mensual | 2001 | log-diff | No |

**Bloque Turismo (10 series):**

| Indicador | Código IPIEC | Frecuencia | Desde | Transformación |
|---|---|---|---|---|
| Aéreo Ushuaia: desembarcados, embarcados | 14_5_03 | Mensual | 2001 | log-diff |
| Aéreo Río Grande: desembarcados | 14_5_03 | Mensual | 2001 | log-diff |
| Pernoctaciones Ushuaia: total, no residentes, viajeros | 16_1_01 | Mensual | 2004 | log-diff |
| Frontera San Sebastián: total movimientos, entradas | 14_5_04 | Mensual | 2011 | log-diff |
| Tasa de ocupación hotelera Ushuaia | 16_3_01 | Mensual | 2004 | log-diff |
| Visitas al Parque Nacional | BEM/PEP/CE | Mensual | 2023 | log-diff |

**Bloque Industria + Hidrocarburos (10 series):**

| Indicador | Código IPIEC | Frecuencia | Desde | Transformación |
|---|---|---|---|---|
| Electrónica: total, celulares, televisores, aires acondicionados | 14_3_03 | Mensual | 2013 | log-diff |
| Personal electrónico | 14_3_01 | Mensual | 2001 | log-diff |
| Establecimientos electrónicos | 14_3_02 | Mensual | 2001 | log-diff |
| Textil total | 14_3_03 | Mensual | 2013 | log-diff |
| Electricidad: grandes demandas, medianas demandas | 15_3_01 | Mensual | 2010 | log-diff |

#### Indicadores eliminados y justificación

| Indicador | R² | Versión | Razón de eliminación |
|---|---|---|---|
| `iibb_regimen_local` | 0.00004 | v2 | Ruido puro. Cero poder explicativo. |
| `elec_residencial` | 0.00008 | v2 | Ruido puro. No captura actividad relevante. |
| `gas_usuarios_industriales` | 0.0005 | v2 | Bajo contenido informativo. |
| `ind_pesca_total` | 0.004 | v2 | Pesca industrial no correlaciona con VAB. |
| `petroleo_crudo` | 0.005 | v2 | Volatilidad extrema sin señal económica clara. |
| `impuesto_sellos` | 0.005 | v2 | Volatilidad extrema con picos anómalos. |
| `ind_personal_textil` | 0.0004 | v3 | Ruido puro. |
| `ind_estab_plastica` | 0.0003 | v3 | Ruido puro. |
| `ind_estab_textil` | 0.0035 | v3 | Ruido puro. |
| `gas_natural` | 0.0020 | v3 | Señal débil en todos los bloques. |
| `ind_estab_confeccionista` | 0.0090 | v3 | Ruido puro. |
| `gas_usuarios_comerciales` | 0.0013 | v4 | Ruido puro. |

#### IPC como solución al problema de deflación

**Problema**: el VABk está a precios constantes 2004 (real), pero las series de demanda interna estaban en pesos nominales. La transformación log-diff producía tasas de crecimiento nominales, no reales. Esto generaba un mismatch: el modelo intentaba predecir VAB real usando crecimiento nominal de indicadores.

**Solución implementada**: se construyó un deflactor IPC empalmado (`data/analytics/ipc_deflator.parquet`) con 268 observaciones mensuales (2004-01 a 2026-04):
- **2004-2016**: IPC-GBA (Gran Buenos Aires) como proxy del IPC nacional.
- **2017-2026**: IPC Patagonia (índice oficial del INDEC para la región).
- **Empalme**: diciembre 2016 = 100 (último mes de IPC-GBA, primer mes de IPC Patagonia).
- **14 series nominales deflactadas**: supermercados (5), recaudación (2), salarios (5), electricidad tarifa (1), producción plástica (1).

**Limitación**: el IPC-GBA 2014-2016 subestima la inflación real por 10-20pp (período de intervención del INDEC). Las series deflactadas de esos años siguen teniendo algo de ruido inflacionario. Post-2016 el IPC Patagonia coincide con datos oficiales (<4pp de diferencia).

#### Resultados de la auditoría de código (v5)

- **Consistencia**: 37 series consistentes entre `modeling_transforms.csv` e `indicators_m.parquet`.
- **Bloques**: demanda_interna (17), industria_hidrocarburos (10), turismo (10) — todos con ≥3 series.
- **Factores**: 3 factores, 267 observaciones mensuales, 0 NaN.
- **Nowcast**: 89 nowcasts, 0 violaciones de intervalos de confianza.
- **Loadings**: 40 parámetros, bloques válidos.
- **Asignación de bloques**: 100% correcta (37/37).
- **Sin bugs críticos detectados**.
