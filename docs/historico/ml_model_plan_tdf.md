# Plan: Caracterización y Modelo de ML para la Economía de Tierra del Fuego

## Diagnóstico del Proyecto Actual

### Lo que funciona bien
- Pipeline RAP completo y reproducible (5/5 tests passing)
- Parser OOXML nativo sin dependencias pesadas
- Panel canónico de 62K series deduplicadas de 3 fuentes heterogéneas
- 7 controles de calidad automatizados
- Analytics básicos: correlaciones, Granger, VAR, LP, bridge univariado

### Lo que necesita mejora radical

| Aspecto | Estado actual | Estado deseado |
|---|---|---|
| **Bridge nowcasting** | Solo screening univariado + OLS simple | Ensemble de Bridge, MIDAS, DFM, ML |
| **Feature engineering** | 4 transformaciones básicas (level, diff1, pct1, yoy) | PCA, diffusion indices, rolling stats, interacciones, factores sectoriales |
| **Manejo de frecuencia mixta** | Anualización por media (pierde información intra-trimestral) | U-MIDAS, blocking, nowcast updating con ragged edge |
| **Modelos ML** | Ninguno | LASSO, Elastic Net, Random Forest, XGBoost, Macroeconomic RF |
| **Validación** | Sin out-of-sample formal | Rolling window, Diebold-Mariano, Giacomini-White |
| **Interpretabilidad** | Sin explainability | SHAP values, GTVPs, feature importance económico |
| **Detección de regímenes** | Z-score simple (>2) | Macroeconomic Random Forest con time-varying parameters |
| **Benchmarking** | Sin benchmarks | AR(1), Random Walk, DFM como baseline obligatorio |
| **Caracterización económica** | Inexistente | Análisis estructural completo: ciclos, sectores, volatilidad, spillovers |

---

## Parte 1: Caracterización Económica de TdF

### 1.1 Análisis Estructural del PGB

**Objetivo**: Entender la economía fueguina antes de modelar.

**Módulo**: `src/tdf_pipeline/characterization/structural_analysis.py`

```
Análisis a implementar:
├── 1. Descomposición sectorial del PGB
│   ├── Contribución marginal de cada sector (A-P) al crecimiento
│   ├── Descomposición shift-share: efecto composición vs efecto crecimiento
│   ├── Concentración de Herfindahl-Hirschman por sector
│   └── Análisis de co-movimiento sectorial (correlación cruzada)
│
├── 2. Identificación del ciclo económico
│   ├── Filtro HP (λ=1600 para anual, λ=129600 para mensual)
│   ├── Filtro Baxter-King (pasa-banda 6-32 trimestres)
│   ├── Fechas de picos y valles (algoritmo Bry-Boschan)
│   └── Duración y amplitud de expansiones vs recesiones
│
├── 3. Volatilidad y riesgo macro
│   ├── Volatilidad rolling (ventana 12/24/36 meses)
│   ├── Modelos GARCH(1,1) para series clave
│   ├── Value-at-Risk del crecimiento económico
│   └── Análisis de colas (skewness, kurtosis condicional)
│
├── 4. Estacionalidad
│   ├── Descomposición STL (Seasonal-Trend decomposition using LOESS)
│   ├── Patrones estacionales por sector
│   └── X-13ARIMA-SEATS (si hay datos suficientes)
│
└── 5. Spillovers y conectividad
    ├── Red de correlaciones parciales (graphical LASSO)
    ├── Spillover index de Diebold-Yilmaz
    └── Identificación de sectores "centro" vs "periferia"
```

**Output esperado**: Dashboard de caracterización con:
- Gráfico de contribución sectorial apilada al PGB
- Ciclo económico con fechas de turning points
- Heatmap de co-movimiento sectorial
- Red de spillovers entre sectores
- Perfil estacional de las principales series

### 1.2 Análisis de Propiedades Estadísticas del Panel

**Módulo**: `src/tdf_pipeline/characterization/panel_diagnostics.py`

```
├── Estacionariedad
│   ├── ADF test por serie (con selección automática de lags)
│   ├── KPSS test (null: estacionario)
│   ├── PP test (robusto a heterocedasticidad)
│   └── Resumen: % series I(0), I(1), I(2)
│
├── Cointegración
│   ├── Test de Engle-Granger (bivariado con PGB)
│   ├── Test de Johansen (sistemas pequeños)
│   └── Pares cointegrados: relaciones de largo plazo
│
├── Quiebras estructurales
│   ├── Test de Chow (puntos conocidos: 2008, 2020)
│   ├── Test de Bai-Perron (múltiples breakpoints endógenos)
│   └── Test de CUSUM (estabilidad paramétrica)
│
└── Calidad de datos
    ├── Matrix plot de missingness patterns
    ├── Tasa de actualización por fuente
    ├── Revisión de vintages (si hay datos en tiempo real)
    └── Outlier detection (Isolation Forest, MAD)
```

### 1.3 Construcción de Indicadores Sintéticos

**Módulo**: `src/tdf_pipeline/characterization/synthetic_indicators.py`

```
├── Diffusion Indexes
│   ├── % de series en expansión (encima de su tendencia)
│   ├── Diffusion index ponderada por volatilidad
│   └── Diffusion index por dominio (empleo, energía, comercio, etc.)
│
├── Coincident Index
│   ├── Modelo de Stock-Watson (factor dinámico)
│   ├── Índice compuesto de actividad económica de TdF
│   └── Validación contra PGB conocido
│
├── Financial Conditions Index (adaptado)
│   ├── Si hay datos de crédito, tasas, morosidad
│   └── PCA de variables financieras provinciales
│
└── Economic Policy Uncertainty Proxy
    ├── Volatilidad de series de empleo registrado
    ├── Dispersión de expectativas sectoriales
    └── Frecuencia de términos de incertidumbre (si hay texto)
```

---

## Parte 2: Feature Engineering de Primer Nivel

### 2.1 Transformaciones Avanzadas

**Módulo**: `src/tdf_pipeline/features/advanced_transforms.py`

```python
# Basado en: Goulet Coulombe (2022) - "Macroeconomic Data Transformations Matter"

Transformaciones a implementar:

1. Growth rates (ya existe pct1, mejorar):
   - Log differences: log(x_t) - log(x_{t-1})
   - Year-over-year: log(x_t) - log(x_{t-12})
   - 3-month annualized: 4/3 * [log(x_t) - log(x_{t-3})]

2. Level transformations:
   - Deviation from trend (HP filter residual)
   - Deviation from moving average (12/24/36 month)
   - Z-score cross-sectional (relative to other series)

3. Volatility features:
   - Rolling standard deviation (6/12/24 months)
   - Realized volatility (sum of squared daily changes, si hay datos diarios)
   - GARCH(1,1) conditional variance

4. Momentum features:
   - Rate of change acceleration: Δ²x_t
   - Moving average crossover: MA(3) - MA(12)
   - Relative strength vs aggregate

5. Cross-sectional features:
   - Principal components (PC1-PC10 del panel mensual)
   - Factor scores (from DFM estimation)
   - Cluster assignments (k-means de series por comportamiento)

6. Interaction features:
   - Sector × tiempo (interacciones de dominio con tendencias)
   - Hard data × soft data (si hay encuestas/confianza)
   - Domestic × external (si hay datos de comercio exterior)

7. Ragged-edge handling:
   - Last available value carry-forward
   - Kalman filter imputation
   - Factor-model based nowcast de valores faltantes
```

### 2.2 Selección y Agrupamiento de Predictores

**Módulo**: `src/tdf_pipeline/features/predictor_groups.py`

```
Grupos de predictores (basado en literatura de nowcasting):

├── Hard data (datos duros, cuantitativos)
│   ├── Producción: industria, construcción, energía
│   ├── Comercio: ventas, importaciones, exportaciones
│   ├── Empleo: registrados, masa salarial
│   ├── Precios: IPC, índices de precios sectoriales
│   └── Sector externo: comercio exterior, turismo
│
├── Soft data (datos blandos, cualitativos/encuestas)
│   ├── Si hay encuestas de expectativas
│   ├── Si hay indicadores de confianza
│   └── Si no: proxies de soft data (volatilidad como incertidumbre)
│
├── Financial data
│   ├── Si hay datos crediticios
│   └── Si no: omitir este grupo
│
├── External data
│   ├── Variables nacionales (PIB Argentina, tipo de cambio)
│   ├── Variables globales (commodities, VIX)
│   └── Datos de Patagonia/regiones vecinas
│
└── Derived features
    ├── Principal components (PC1-PC10)
    ├── Diffusion indexes
    └── Factor scores from DFM
```

---

## Parte 3: Modelo de Nowcasting - Arquitectura Multi-Nivel

### 3.1 Jerarquía de Modelos

Basado en la evidencia empírica más reciente:

| Nivel | Modelos | Referencia clave | Rol |
|---|---|---|---|
| **Tier 0: Benchmarks** | Random Walk, AR(1), AR(p) | Faust & Wright (2013) | Línea base imposible de ignorar |
| **Tier 1: Econométricos** | Bridge, DFM, U-MIDAS, Factor-MIDAS | Giannone et al. (2008), Bok et al. (2018) | Core del nowcasting central bancario |
| **Tier 2: ML Lineal** | LASSO, Elastic Net, Ridge | Tibshirani (1996), Zou & Hastie (2005) | Selección de variables + regularización |
| **Tier 3: ML No-lineal** | Random Forest, XGBoost, SVR | de Winter (2024), Tenorio & Perez (2024) | Captura no-linealidades y regímenes |
| **Tier 4: Time-Varying** | Macroeconomic RF, TVP-VAR | Goulet Coulombe (2024), Primiceri (2005) | Parámetros que evolucionan en el tiempo |
| **Tier 5: Ensemble** | Stacking, Bayesian Model Averaging | Timmermann (2006) | Combina fortalezas de todos |

### 3.2 Especificación Detallada por Modelo

#### MODELO 1: Bridge Equations (Baseline econométrico)

```python
# src/tdf_pipeline/models/bridge.py

"""
Bridge equations: la base del nowcasting en bancos centrales.

Especificación:
    ΔPGB_t = α + Σ β_i · X_i,t + ε_t

donde X_i,t son indicadores mensualizados:
    - Media anualizada del indicador en el trimestre t
    - Último mes disponible (nowcast)
    - Promedio de meses disponibles (ragged edge)

Referencias:
    - D'Amato, Garegnani & Blanco (2014), BCRA WP 74
    - Akepanidtaworn & Akepanidtaworn (2025), IMF WP 2025/252
"""

class BridgeNowcaster:
    """
    Implementación de ecuaciones puente con:
    - Selección de predictores por Granger causality + criterio económico
    - Ragged-edge handling (datos incompletos en el trimestre corriente)
    - Nowcast updating a medida que llegan nuevos datos
    """
    
    # Especificaciones:
    # 1. Bridge simple: un predictor a la vez
    # 2. Bridge múltiple: top-K predictores por AIC/BIC
    # 3. Bridge con factores: Bridge(ΔPGB, PC1, PC2, ..., PCk)
    # 4. Bridge con AR: Bridge-AR(ΔPGB, X, AR terms)
```

#### MODELO 2: Dynamic Factor Model (DFM)

```python
# src/tdf_pipeline/models/dynamic_factor_model.py

"""
Dynamic Factor Model: el estándar de oro del nowcasting.

Especificación:
    X_t = Λ · F_t + e_t          (ecuación de medición)
    F_t = A_1 · F_{t-1} + ... + A_p · F_{t-p} + u_t  (ecuación de transición)
    PGB_t = β · F_t + ε_t        (ecuación de interés)

Estimación:
    - Kalman filter (máxima verosimilitud)
    - EM algorithm (para datos con missing values / ragged edge)
    - Two-step PCA (Stock & Watson, 2002)

Referencias:
    - Stock & Watson (2002), "Macroeconomic Forecasting Using Diffusion Indexes"
    - Giannone, Reichlin & Small (2008), "Nowcasting GDP"
    - Bok, Caratelli, Giannone, Rünstler, Reichlin & Tambalotti (2018), FRBNY
    - Cascaldi-Garcia, Luciani & Modugno (2023), Fed IFDP 1385
"""

class DynamicFactorModel:
    """
    Implementación con:
    - Estimación por Kalman filter con EM para missing data
    - Selección del número de factores por Bai & Ng (2002) IC criteria
    - Nowcast updating con ragged edge (datos que llegan asincrónicamente)
    - Descomposición de sorpresas: cuánto cambia el nowcast con cada nueva data release
    """
    
    # Número de factores:
    # - Criterio IC_p1, IC_p2, IC_p3 de Bai & Ng (2002)
    # - Varianza explicada acumulada (>70%)
    # - Validación cruzada out-of-sample
    
    # Ragged edge handling:
    # - Kalman filter naturalmente maneja missing values
    # - Nowcast se actualiza cada vez que llega un nuevo dato mensual
```

#### MODELO 3: U-MIDAS (Unrestricted Mixed Data Sampling)

```python
# src/tdf_pipeline/models/umidas.py

"""
U-MIDAS: regresión con datos de frecuencia mixta sin restricciones funcionales.

Especificación:
    PGB_t = α + Σ φ_i · PGB_{t-i} + Σ_k Σ_j β_{k,j} · X_{k, t-j/m} + ε_t

donde:
    - PGB_t es trimestral
    - X_{k, t-j/m} son los j rezagos mensuales del predictor k
    - m = 3 (ratio trimestral/mensual)
    - Sin función de polinomio distribuido (unrestricted)

Ventaja clave sobre Bridge:
    - No requiere anualizar los indicadores mensuales
    - Cada mes dentro del trimestre tiene su propio coeficiente
    - Captura el patrón de relevancia intra-trimestral

Referencias:
    - Ghysels, Santa-Clara & Valkanov (2004), "The MIDAS Touch"
    - Foroni, Marcellino & Schumacher (2015), "U-MIDAS"
    - Marcellino & Schumacher (2010), "Factor-MIDAS for German GDP"
    - Bank of England (2025), "SC-MIDAS for UK GDP"
"""

class UMidasNowcaster:
    """
    Implementación con:
    - U-MIDAS simple: un predictor a la vez
    - U-MIDAS con factores: Factor-UMIDAS(PC1, ..., PCk)
    - U-MIDAS con LASSO: Sparse-UMIDAS (Babii, Ghysels & Striaukas, 2022)
    - SC-MIDAS: Staggered-Combination (Bank of England, 2025)
    """
    
    # Lag structure:
    # - 6 rezagos mensuales (2 trimestres) como default
    # - BIC para selección óptima
    # - Beta polynomials como alternativa restringida
```

#### MODELO 4: LASSO / Elastic Net (ML Lineal)

```python
# src/tdf_pipeline/models/regularized_regression.py

"""
Regularized regression: selección automática de predictores.

LASSO (Tibshirani, 1996):
    min_β Σ(y_t - X_t·β)² + λ·Σ|β_j|

Elastic Net (Zou & Hastie, 2005):
    min_β Σ(y_t - X_t·β)² + λ·[α·Σ|β_j| + (1-α)·Σβ_j²]

Por qué son relevantes para TdF:
    - 62K series → p >> n problema clásico
    - LASSO hace feature selection automática
    - Elastic Net maneja multicolinearidad (común en datos macro)
    - IMF (2025): "LASSO and Elastic Net perform best among ML algorithms"

Referencias:
    - Tibshirani (1996), "Regression Shrinkage and Selection via the Lasso"
    - Zou & Hastie (2005), "Regularization and Variable Selection via the Elastic Net"
    - Babii, Ghysels & Striaukas (2022), "Machine Learning for Macroeconomic Forecasting"
    - Cashin, Han, Sabuga, Xie & Zhang (2025), IMF WP 2025/217
    - Akepanidtaworn & Akepanidtaworn (2025), IMF WP 2025/252
"""

class RegularizedNowcaster:
    """
    Implementación con:
    - LASSO, Ridge, Elastic Net
    - Cross-validation temporal (expanding window, NO k-fold aleatorio)
    - Adaptive LASSO (pesos basados en OLS inicial)
    - Sparse-group LASSO (Babii et al., 2022): selección a nivel de grupo + individual
    - Sign restrictions: forzar signos basados en teoría económica
    """
    
    # Hyperparameter tuning:
    # - λ por time-series cross-validation (rolling/expanding)
    # - α (mixing) por grid search: [0.1, 0.3, 0.5, 0.7, 0.9]
    # - NO k-fold aleatorio (viola dependencia temporal)
    
    # Feature selection post-LASSO:
    # - Coeficientes no-nulos → predictores seleccionados
    # - Stability selection: repetir con sub-muestras
    # - Economic judgment: forzar inclusión de variables clave
```

#### MODELO 5: Random Forest / XGBoost (ML No-lineal)

```python
# src/tdf_pipeline/models/tree_ensemble.py

"""
Tree ensemble methods: capturan no-linealidades en la relación predictores→PGB.

Random Forest (Breiman, 2001):
    - Promedio de árboles de regresión con bagging
    - Cada árbol ve un subconjunto aleatorio de features
    - Robusto a overfitting por promediado

XGBoost (Chen & Guestrin, 2016):
    - Gradient boosting con árboles
    - Regularización L1/L2 integrada
    - Manejo nativo de missing values

Por qué son relevantes:
    - de Winter (2024): "Random Forest provides the most accurate nowcasts"
    - Tenorio & Perez (2024): "GBM reduces errors 20-25% vs AR and DFM"
    - Goulet Coulombe (2022): "Nonlinearity is the true game changer"
    - Particularmente útiles en crisis y regímenes de alta incertidumbre

Referencias:
    - Breiman (2001), "Random Forests"
    - Chen & Guestrin (2016), "XGBoost: A Scalable Tree Boosting System"
    - de Winter (2024), "Nowcasting GDP using machine learning methods", AStA
    - Tenorio & Perez (2024), "GDP nowcasting with ML and unstructured data"
    - Goulet Coulombe et al. (2022), JAE 37(5):920-964
"""

class TreeEnsembleNowcaster:
    """
    Implementación con:
    - Random Forest (scikit-learn)
    - XGBoost (xgboost library)
    - LightGBM (alternativa más rápida)
    - SHAP values para interpretabilidad
    - Feature importance por ganancia/permutación
    """
    
    # Hyperparameters clave:
    # Random Forest:
    #   - n_estimators: 500-2000
    #   - max_depth: 3-8 (árboles poco profundos para macro)
    #   - min_samples_leaf: 5-20 (evitar overfitting)
    #   - max_features: sqrt(p) o log2(p)
    
    # XGBoost:
    #   - learning_rate: 0.01-0.1
    #   - max_depth: 3-6
    #   - subsample: 0.7-0.9
    #   - colsample_bytree: 0.5-0.8
    #   - reg_alpha, reg_lambda: 0.01-1.0
    
    # CRÍTICO: Time-series CV, NO random split
    # - Expanding window con gap (para evitar data leakage)
```

#### MODELO 6: Macroeconomic Random Forest (Time-Varying Parameters)

```python
# src/tdf_pipeline/models/macro_rf.py

"""
Macroeconomic Random Forest (MRF): el modelo más sofisticado.

Idea central:
    y_t = X_t · β_t + ε_t
    
donde β_t varía en el tiempo según un Random Forest:
    β_t = RF(S_t; θ)

S_t = "state variables" que determinan el régimen:
    - Volatilidad macroeconómica
    - Condiciones financieras
    - Indicadores de incertidumbre
    - Fase del ciclo económico

Qué captura automáticamente:
    - Structural breaks (quiebras estructurales)
    - Regime switching (cambios de régimen)
    - Threshold effects (efectos umbral)
    - Smooth transitions (transiciones suaves)
    - Time-varying coefficients (coeficientes que evolucionan)

Output principal: GTVPs (Generalized Time-Varying Parameters)
    - β_t estimado para cada período
    - Directamente interpretable (a diferencia de RF estándar)
    - Intervalos de credibilidad por Bayesian Bootstrap

Referencias:
    - Goulet Coulombe (2024), "The macroeconomy as a random forest", JAE 39(3):401-421
    - Goulet Coulombe et al. (2022), "How is ML useful for macro forecasting?", JAE 37(5)
    - Package: pip install MacroRandomForest
"""

class MacroeconomicRandomForest:
    """
    Implementación usando el paquete MacroRandomForest.
    
    Especificación para TdF:
    - Ecuación lineal: ΔPGB_t = β_0,t + β_1,t · PC1_t + ... + β_k,t · PCk_t + ε_t
    - State variables S_t: volatilidad rolling, difusión index, régimen de volatilidad
    - Random walk regularization para suavizar β_t
    - Bayesian Bootstrap para intervalos de credibilidad
    """
    
    # Ventajas sobre RF estándar:
    # 1. Interpretable: los GTVPs son coeficientes económicos
    # 2. Maneja persistencia: random walk shrinkage
    # 3. Captura TODAS las formas de no-linealidad temporal
    # 4. forecasting gains sobre RF plain y modelos lineales
    
    # Para TdF específicamente:
    # - La economía fueguina tiene cambios regulatorios frecuentes
    # - El régimen de promoción industrial genera quiebras estructurales
    # - MRF detecta estos cambios endógenamente
```

### 3.3 Ensemble y Forecast Combination

```python
# src/tdf_pipeline/models/ensemble.py

"""
Combinación de pronósticos: el ensemble supera a cualquier modelo individual.

Métodos:
    1. Simple average: ŷ = (1/K) · Σ ŷ_k
    2. Weighted average (por performance histórica): ŷ = Σ w_k · ŷ_k
    3. Bayesian Model Averaging: w_k ∝ exp(-BIC_k / 2)
    4. Stacking (meta-learner): ŷ = g(ŷ_1, ŷ_2, ..., ŷ_K)
    5. Performance-based dynamic weights: pesos que evolucionan

Referencias:
    - Timmermann (2006), "Forecast Combinations"
    - Aiolfi & Timmermann (2006), "Persistence in Forecasting Performance"
    - Garegnani, Blanco, D'Amato & Dogliolo (2017), BCRA: "combination significantly improves"
    - de Winter (2024): RF + LASSO + DFM ensemble
"""

class ForecastEnsemble:
    """
    Implementación con:
    - Simple average (baseline de combinación)
    - Performance-weighted (RMSE rolling de 4/8/12 trimestres)
    - BMA (Bayesian Model Averaging)
    - Stacking con meta-learner (LASSO o Ridge)
    - Dynamic weights: pesos que cambian según régimen
    """
```

---

## Parte 4: Validación Rigurosa

### 4.1 Diseño de Evaluación Out-of-Sample

```python
# src/tdf_pipeline/evaluation/forecast_evaluation.py

"""
Validación pseudo-real-time: como se haría en un banco central.

Diseño:
    ┌─────────────────────────────────────────────────┐
    │ Training: 2004-2014  │  Test: 2015-2016        │  ← Fold 1
    │ Training: 2004-2015  │  Test: 2017-2018        │  ← Fold 2
    │ Training: 2004-2016  │  Test: 2019-2020        │  ← Fold 3
    │ Training: 2004-2017  │  Test: 2021-2022        │  ← Fold 4
    │ Training: 2004-2018  │  Test: 2023-2024        │  ← Fold 5
    └─────────────────────────────────────────────────┘
    Expanding window (NO rolling): maximiza uso de datos escasos

Horizontes de nowcast:
    - h=-2: 2 trimestres antes del target (forecast)
    - h=-1: 1 trimestre antes del target (forecast)
    - h=0,M1: 1er mes del trimestre target (nowcast temprano)
    - h=0,M2: 2do mes del trimestre target (nowcast intermedio)
    - h=0,M3: 3er mes del trimestre target (nowcast tardío)
    - h=+1: 1 trimestre después (backcast)

Métricas:
    - RMSFE: Root Mean Squared Forecast Error
    - MAFE: Mean Absolute Forecast Error
    - Diebold-Mariano test: significancia de diferencias
    - Giacomini-White test: igualdad de capacidad predictiva
    - Directional accuracy: % de veces que acierta la dirección
    - Turning point detection: sensibilidad y especificidad
"""
```

### 4.2 Tests Estadísticos de Comparación

```python
# src/tdf_pipeline/evaluation/statistical_tests.py

"""
Tests formales de comparación de modelos.

1. Diebold-Mariano (1995):
    H0: E[L(e_A)] = E[L(e_B)]
    - Función de pérdida cuadrática y absoluta
    - Ajuste por autocorrelación (Newey-West)

2. Giacomini-White (2006):
    - Test de igualdad condicional (no solo marginal)
    - Detecta si un modelo es mejor en ciertos regímenes

3. Model Confidence Set (Hansen, Lunde & Nason, 2011):
    - Identifica el conjunto de modelos "no inferior"
    - Más robusto que comparaciones par a par

4. Clark-West test (2007):
    - Para comparar modelos anidados (ej: AR vs AR+predictores)
    - Ajuste necesario porque el modelo más grande tiene más parámetros
"""
```

---

## Parte 5: Explainability y Narrativa Económica

### 5.1 SHAP Values para Modelos No-lineales

```python
# src/tdf_pipeline/explainability/shap_analysis.py

"""
SHAP (SHapley Additive exPlanations): descomposición aditiva de predicciones.

Para cada nowcast ŷ_t:
    ŷ_t = φ_0 + Σ φ_j · x_{j,t}

donde φ_j es la contribución de SHAP del predictor j.

Aplicaciones para TdF:
    - ¿Qué indicadores están impulsando el nowcast corriente?
    - ¿Cómo cambian las contribuciones a lo largo del tiempo?
    - ¿Qué sectores son más relevantes en cada régimen?
    - Narrativa automática: "El nowcast subió porque X e Y mejoraron"

Referencias:
    - Lundberg & Lee (2017), "A Unified Approach to Interpreting Model Predictions"
    - de Winter (2024): usa SHAP para interpretar Random Forest en nowcasting
"""
```

### 5.2 GTVP Interpretation (Macroeconomic RF)

```python
# src/tdf_pipeline/explainability/gtvp_analysis.py

"""
Análisis de Generalized Time-Varying Parameters.

Para cada coeficiente β_{j,t}:
    - Plot de evolución temporal
    - Intervalos de credibilidad (Bayesian Bootstrap)
    - Identificación de períodos de cambio significativo
    - Interpretación económica: "El efecto del empleo sobre el PGB se duplicó en 2020"

Narrativa automática:
    "En el trimestre corriente, los principales impulsores del PGB son:
     1. Empleo registrado (contribución: +0.8pp)
     2. Consumo energético (contribución: +0.5pp)
     3. Turismo (contribución: -0.2pp)"
"""
```

---

## Parte 6: Implementación - Plan de Desarrollo

### Fase 1: Caracterización Económica (Semanas 1-3)

| Semana | Tarea | Output |
|---|---|---|
| 1 | `structural_analysis.py`: descomposición sectorial, ciclo, volatilidad | Gráficos de caracterización |
| 2 | `panel_diagnostics.py`: estacionariedad, cointegración, breakpoints | Reporte de propiedades estadísticas |
| 3 | `synthetic_indicators.py`: diffusion indexes, coincident index | Indicadores sintéticos |

### Fase 2: Feature Engineering (Semanas 4-5)

| Semana | Tarea | Output |
|---|---|---|
| 4 | `advanced_transforms.py`: todas las transformaciones avanzadas | Panel de features (~500+ columnas) |
| 5 | `predictor_groups.py`: agrupamiento, PCA, factor scores | Matriz de predictores organizada |

### Fase 3: Modelos Core (Semanas 6-10)

| Semana | Tarea | Output |
|---|---|---|
| 6 | `bridge.py` + `umidas.py`: Bridge y U-MIDAS | Nowcasts de modelos econométricos |
| 7 | `dynamic_factor_model.py`: DFM con Kalman filter | Nowcasts del DFM |
| 8 | `regularized_regression.py`: LASSO, Elastic Net | Nowcasts con selección de variables |
| 9 | `tree_ensemble.py`: Random Forest, XGBoost | Nowcasts no-lineales + SHAP |
| 10 | `macro_rf.py`: Macroeconomic Random Forest | GTVPs y nowcasts time-varying |

### Fase 4: Ensemble y Validación (Semanas 11-13)

| Semana | Tarea | Output |
|---|---|---|
| 11 | `ensemble.py`: combinación de pronósticos | Nowcast ensemble |
| 12 | `forecast_evaluation.py`: evaluación out-of-sample | Tabla de RMSFE por modelo/horizonte |
| 13 | `statistical_tests.py`: DM, GW, MCS tests | Significancia estadística |

### Fase 5: Explainability y Notebook (Semanas 14-15)

| Semana | Tarea | Output |
|---|---|---|
| 14 | `shap_analysis.py` + `gtvp_analysis.py`: explainability | Narrativa económica automática |
| 15 | Actualización de `notebook_builder.py`: incluir todos los modelos | Notebook científico completo |

---

## Dependencias Nuevas Requeridas

```toml
# Agregar a pyproject.toml

[project.dependencies]
# Ya existentes:
# pandas, numpy, statsmodels, scipy, pyarrow, nbformat, matplotlib, requests, beautifulsoup4

# Nuevas:
scikit-learn>=1.4          # LASSO, Elastic Net, Random Forest, PCA
xgboost>=2.0               # Gradient boosting
lightgbm>=4.0              # Alternative boosting (más rápido)
shap>=0.44                 # Explainability
MacroRandomForest>=1.0     # Macroeconomic Random Forest (Goulet Coulombe)
arch>=6.0                  # GARCH models
linearmodels>=6.0          # Panel data, Fama-MacBeth
pmdarima>=2.0              # Auto-ARIMA, Bry-Boschan
tslearn>=0.6               # Time series clustering
```

---

## Estructura Final del Proyecto

```
src/tdf_pipeline/
├── config.py
├── utils_logging.py
├── notebook_builder.py
├── io/
│   ├── ipiec_registry.py
│   ├── downloader.py
│   └── excel_xml.py
├── processing/
│   ├── pipeline_runner.py
│   ├── extract_local_workbooks.py
│   ├── extract_ipiec_workbooks.py
│   ├── pgb_closure_parser.py
│   ├── harmonize_panel.py
│   ├── pgb_integration.py
│   └── qa_checks.py
├── analytics/                      # EXISTENTE (mejorar)
│   ├── transformations.py          # → expandir con advanced_transforms
│   ├── correlations.py
│   ├── causality.py
│   ├── structural_pgb.py
│   └── bridge_nowcasting.py        → reemplazar con bridge.py nuevo
│
├── characterization/               # NUEVO
│   ├── structural_analysis.py      # Descomposición sectorial, ciclo, volatilidad
│   ├── panel_diagnostics.py        # Estacionariedad, cointegración, breakpoints
│   └── synthetic_indicators.py     # Diffusion indexes, coincident index
│
├── features/                       # NUEVO
│   ├── advanced_transforms.py      # 500+ features
│   └── predictor_groups.py         # Agrupamiento, PCA, factor scores
│
├── models/                         # NUEVO (corazón del proyecto)
│   ├── bridge.py                   # Bridge equations
│   ├── dynamic_factor_model.py     # DFM con Kalman filter
│   ├── umidas.py                   # U-MIDAS, Factor-MIDAS
│   ├── regularized_regression.py   # LASSO, Elastic Net, Ridge
│   ├── tree_ensemble.py            # Random Forest, XGBoost
│   ├── macro_rf.py                 # Macroeconomic Random Forest
│   └── ensemble.py                 # Forecast combination
│
├── evaluation/                     # NUEVO
│   ├── forecast_evaluation.py      # RMSFE, MAFE, expanding window
│   └── statistical_tests.py        # DM, GW, MCS tests
│
└── explainability/                 # NUEVO
    ├── shap_analysis.py            # SHAP values
    └── gtvp_analysis.py            # GTVP interpretation
```

---

## Referencias Bibliográficas Completas

### Nowcasting y GDP Forecasting
1. **Giannone, Reichlin & Small (2008)**, "Nowcasting: The real-time informational content of macroeconomic data releases", Journal of Monetary Economics.
2. **Bok, Caratelli, Giannone, Rünstler, Reichlin & Tambalotti (2018)**, "Macroeconomic Nowcasting and Forecasting with Big Data", FRBNY Staff Reports.
3. **Cascaldi-Garcia, Luciani & Modugno (2023)**, "Nowcasting GDP with Dynamic Factor Models", Fed IFDP 1385.
4. **de Winter (2024)**, "Nowcasting GDP using machine learning methods", AStA Advances in Statistical Analysis.
5. **Arro-Cannarsa & Scheufele (2024)**, "Nowcasting GDP: what are the gains from ML algorithms?", SNB Working Paper 2024-06.
6. **Akepanidtaworn & Akepanidtaworn (2025)**, "GDP Nowcasting Performance: Traditional vs ML", IMF WP 2025/252.
7. **Cashin, Han, Sabuga, Xie & Zhang (2025)**, "Parameter Proliferation in Nowcasting", IMF WP 2025/217.
8. **Tenorio & Perez (2024)**, "Monthly GDP nowcasting with ML and Unstructured Data", BCRP WP 2024-019.

### MIDAS y Mixed Frequency
9. **Ghysels, Santa-Clara & Valkanov (2004)**, "The MIDAS Touch: Mixed Data Sampling Regression Models".
10. **Foroni, Marcellino & Schumacher (2015)**, "U-MIDAS: MIDAS regressions with unrestricted lag polynomials".
11. **Marcellino & Schumacher (2010)**, "Factor-MIDAS for Now- and Forecasting with Ragged-Edge Data", Oxford Bulletin.
12. **Bank of England (2025)**, "Nowcasting GDP at the BoE: a Staggered-Combination MIDAS approach".

### Machine Learning en Macroeconomía
13. **Goulet Coulombe et al. (2022)**, "How is Machine Learning Useful for Macroeconomic Forecasting?", Journal of Applied Econometrics, 37(5):920-964.
14. **Goulet Coulombe (2024)**, "The macroeconomy as a random forest", Journal of Applied Econometrics, 39(3):401-421.
15. **Babii, Ghysels & Striaukas (2022)**, "Machine Learning for Macroeconomic Forecasting: A Survey", arXiv:2308.10993.
16. **Breiman (2001)**, "Random Forests", Machine Learning, 45:5-32.
17. **Chen & Guestrin (2016)**, "XGBoost: A Scalable Tree Boosting System", KDD.

### Regularización y Feature Selection
18. **Tibshirani (1996)**, "Regression Shrinkage and Selection via the Lasso", JRSS-B.
19. **Zou & Hastie (2005)**, "Regularization and Variable Selection via the Elastic Net", JRSS-B.
20. **Babii, Ghysels & Striaukas (2022)**, "Sparse-group LASSO for Macroeconomic Forecasting".

### Factor Models y DFM
21. **Stock & Watson (2002)**, "Macroeconomic Forecasting Using Diffusion Indexes", JBES.
22. **Bai & Ng (2002)**, "Determining the Number of Factors in Approximate Factor Models", Econometrica.
23. **Doz, Giannone & Reichlin (2012)**, "A Quasi Maximum Likelihood Approach for Large, Approximate Dynamic Factor Models", REStat.

### Forecast Evaluation
24. **Diebold & Mariano (1995)**, "Comparing Predictive Accuracy", JBES.
25. **Giacomini & White (2006)**, "Tests of Conditional Predictive Ability", Econometrica.
26. **Hansen, Lunde & Nason (2011)**, "The Model Confidence Set", Econometrica.
27. **Clark & West (2007)**, "Approximately Normal Tests for Equal Predictive Accuracy in Nested Models", Journal of Econometrics.

### Contexto Argentino
28. **D'Amato, Garegnani & Blanco (2014)**, "GDP Nowcasting: assessing business cycle conditions in Argentina", AAEP.
29. **D'Amato, Garegnani & Blanco (2016)**, "GDP Nowcasting: Assessing the Cyclical Conditions of the Argentine Economy", BCRA WP 74.
30. **Blanco, D'Amato, Dogliolo & Garegnani (2017)**, "Nowcasting GDP in Argentina", BCRA WP.

### Explainability
31. **Lundberg & Lee (2017)**, "A Unified Approach to Interpreting Model Predictions", NeurIPS.
32. **Molnar (2022)**, "Interpretable Machine Learning", lulu.com.

---

## Notas sobre Trade-offs

| Decisión | Trade-off | Recomendación |
|---|---|---|
| Series cortas (~20 años) | ML no-lineal prone a overfitting | Usar LASSO/Elastic Net como primary, RF/XGBoost como complemento con regularización fuerte |
| p >> n (muchos predictores) | Curse of dimensionality | PCA + LASSO en dos pasos, o sparse-group LASSO |
| Datos con missing values | Ragged edge problem | DFM con Kalman filter (maneja missing naturalmente) |
| Interpretabilidad vs performance | Black box vs transparencia | MRF como balance óptimo: performance de ML + GTVPs interpretables |
| Frecuencia mixta (mensual→anual) | Pérdida de información | U-MIDAS > Bridge (no anualiza, usa rezagos mensuales directos) |
