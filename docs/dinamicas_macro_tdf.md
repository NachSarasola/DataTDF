# Dinámicas Macroeconómicas de Tierra del Fuego

Documento de referencia para el pipeline TDF. Describe los canales de transmisión
identificados, los mecanismos que los generan, los indicadores proxy disponibles y
los rezagos estimados.

---

## 1. Canal Turismo → Actividad Comercial

**Mecanismo**: TDF tiene un turismo receptivo concentrado en Ushuaia. El gasto turístico
entra directamente en el comercio local (gastronomía, souvenirs, combustibles, supermercados)
y en hoteles/restaurantes. La transmisión no es instantánea: el hotel paga sueldos con
1-2 meses de rezago; el comercio registra ventas en el momento.

| Mecanismo | Variable proxy | Lag estimado | Evidencia |
|---|---|---|---|
| Turistas → pernoctaciones → ingresos hoteleros | `pernoctaciones_ushuaia`, `toh_ushuaia` | 0m | Simultaneo |
| Pernoctaciones → empleo hotelero | `empleo_transporte_comunicaciones` | 1-2m | EPH/OEDE |
| Turistas → supermercados / IIBB | `supermerc_ventas_total`, `recaudacion_total` | 0-1m | Recaudación |
| Vuelos → combustibles | `aereo_ushuaia_desembarcados`, `combustibles_ventas` | 0m | Simultaneo |
| Turismo → empleo comercio | `empleo_comercio` | 2-3m | OEDE trimestral |

**Estacionalidad**:
- Temporada alta: diciembre-febrero (turismo internacional, cruceros, Fin del Mundo)
- Temporada media: julio (nieve, Cerro Castor, turismo invernal)
- Valle: marzo-junio, agosto-noviembre

---

## 2. Canal Tipo de Cambio → Turismo

**Mecanismo A (receptivo)**: Cuando el peso está devaluado en términos reales (ITCRM alto,
Argentina barata en USD), los turistas extranjeros perciben TDF como destino accesible.
El canal no es inmediato: las reservas se hacen con 1-3 meses de anticipación.

**Mecanismo B (emisivo, negativo)**: Cuando el peso está apreciado en términos reales
(Argentina cara), los argentinos prefieren salir al exterior. Para TDF específicamente,
el drenaje es hacia Punta Arenas (Chile), que compite directamente en fin de semana largo.
Este canal reduce la demanda interna (consumo local cae cuando los residentes salen).

| Variable | Proxy | Lag estimado | Dirección |
|---|---|---|---|
| TC real bilateral vs CLP | `itcrm` | 1-3m | Positivo sobre turismo receptivo |
| TC real vs USD | `tc_nominal` deflactado | 2-4m | Positivo sobre visitantes extranjeros |
| Competitividad vs Punta Arenas | `itcrm` (componente CLP) | 0-1m | Negativo sobre consumo local si peso fuerte |

---

## 3. Canal Sector Público → Demanda Interna

**Importancia**: El Estado (provincial + nacional + municipal) es el mayor empleador de TDF,
con aproximadamente 45% del empleo asalariado formal. La masa salarial pública es la principal
inyección de demanda de la economía provincial.

**Mecanismos**:
1. Ajuste de salarios reales públicos → caída de consumo (ej. 2024, licuación post-devaluación)
2. Empleo público estable → consumo sostenido incluso en recesión privada (amortiguador)
3. Inversión pública → construcción (actúa vía demanda de insumos, no solo empleo)

| Variable | Proxy disponible | Fuente | Frecuencia |
|---|---|---|---|
| Flujo fiscal provincial (proxy) | `depositos_publico` | IPIEC 14_7_01 | Trimestral |
| Salario privado enseñanza | `salario_sector_ensenanza` | IPIEC 21_1_01 | Mensual |
| Salario privado salud | `salario_sector_salud` | IPIEC 21_1_01 | Mensual |
| Inversión pública | `construccion_permisos` (parcial) | IPIEC | Mensual |
| Empleo público total | `empleo_publico_asalariado` | EPH INDEC | Trimestral |

**Cobertura actual**: Las tres primeras series están en el panel desde v9.
`depositos_publico` = depósitos bancarios del gobierno provincial → sube cuando llega
coparticipación, baja cuando se pagan sueldos. `salario_sector_ensenanza/salud` son
salarios privados formales en esas ramas; en TDF siguen de cerca las paritarias públicas
(los gremios docentes y de salud negocian en conjunto con el sector privado).

**Gap pendiente**: EPH microdatos para empleo público total. Script disponible:
`scripts/fetch_eph_tdf.py --from-year 2016`

---

## 4. Canal Hidrocarburos → Industria

**Mecanismo**: TDF tiene producción de petróleo y gas offshore maduros (cuenca Austral).
El precio internacional del crudo determina la rentabilidad de la inversión en nuevos pozos.
El lag es largo: decisión de inversión → licitación → perforación → producción ≈ 6-18 meses.

| Variable | Proxy | Lag estimado | Nota |
|---|---|---|---|
| Precio WTI/Brent | `wti_usd` (FRED) | 6-18m sobre inversión | Cuenca madura, poca exploración nueva |
| Producción crudo | `petroleo_crudo` | 0m (output directo) | En panel |
| Empleo hidro | `empleo_minas_canteras` | 3-6m | OEDE trimestral |
| Consumo gasoil industrial | `combustibles_gasoil` | 0-1m | Proxy actividad industrial |

---

## 5. Canal ZAL + Tipo de Cambio → Electrónica

**Mecanismo**: La Zona Aduanera Especial (ZAL) de TDF exime de aranceles a la producción
local de electrónica (televisores, aires acondicionados, celulares). La competitividad de
esta producción respecto a importaciones depende del TC: con peso depreciado, los importados
se encarecen en pesos y la producción local gana mercado.

| Variable | Proxy | Lag estimado | Nota |
|---|---|---|---|
| TC nominal vs importados | `tc_nominal` | 1-3m | Efecto inventarios |
| Producción TV | `ind_electronica_televisores` | 0m | En panel |
| Producción AA | `ind_electronica_acondaire` | 0m | En panel |
| Demanda eléctrica industrial | `elec_grandes_demandas` | 0m | Proxy producción |

**Riesgo**: Si el TC se aprecia (peso fuerte), las importaciones compiten más barato y la
producción ZAL cae. Sucedió visiblemente en 2016-2018 y 2024.

---

## 6. Canal Crédito → Consumo e Inversión

**Mecanismo**: El crédito bancario amplifica los ciclos. En expansión, las familias toman
préstamos para consumo; las empresas toman crédito para inversión. En contracción, la
restricción crediticia profundiza la caída.

| Variable | Proxy | Lag estimado | Nota |
|---|---|---|---|
| Crédito privado | `prestamos_bancarios` | 1-2m | En panel (trimestral) |
| Depósitos | `depositos_bancarios` | 0m | En panel (trimestral) |
| Construcción | `construccion_permisos` | 0-3m | Solo desde 2021 |

---

## 7. Estacionalidad y Shocks Exógenos

### Calendario turístico
- **Enero-febrero**: temporada alta internacional. Cruceros con cuota anual (PREFECTURA).
- **Julio**: temporada nieve. Cerro Castor. Turismo nacional.
- **Marzo**: caída abrupta post-verano. Efecto pronunciado en IIBB y TOH.

### Shocks identificados en el período histórico

| Fecha | Evento | Canal principal | Impacto |
|---|---|---|---|
| 2002 | Salida convertibilidad | TC | Turismo receptivo sube, consumo importado cae |
| 2009 | Crisis financiera global | WTI + comercio | Industria contrae, recuperación rápida |
| 2016 | Apertura importaciones | ZAL + TC | Electrónica cae, ajuste comercio |
| 2018-2019 | Crisis cambiaria | TC + crédito | Devaluación, caída consumo real |
| 2020 | COVID-19 ASPO | Turismo total | Turismo = 0, demanda interna cae 30%+ |
| 2021 | Reapertura | Turismo | Recuperación gradual, acumulación demanda |
| 2023-2024 | Cambio gobierno + ajuste | Sector público | Salarios reales caen, licuación demanda |
| 2024 | Devaluación dic-2023 | TC + ZAL | Electrónica mejora vs importados, turismo receptivo ↑ |

---

## 8. Lo que el panel NO captura (gaps conocidos)

| Gap | Variable ausente | Impacto potencial | Fuente candidata |
|---|---|---|---|
| Sector público total | Empleo público no-OEDE | Alto (45% empleo) | EPH INDEC (`fetch_eph_tdf.py`) |
| Flujo fiscal (proxy en panel) | `depositos_publico`, `salario_sector_ensenanza/salud` | Parcial | IPIEC 14_7_01 + 21_1_01 |
| Turismo cruceros | Pasajeros cruceros | Estacional dic-feb | PREFECTURA |
| Tipo de cambio real | ITCRM | Canal competitividad | BCRA API |
| Precio energía | WTI | Canal hidrocarburos | FRED |
| Salarios reales privados | IPC TDF para deflactar salarios | Poder adquisitivo | INDEC IPC |
| Gasto público provincial | Presupuesto ejecutado | Demanda directa | Ministerio de Hacienda TDF |
| Comercio con Chile | Flujo fronterizo | Canal emisivo | Aduana |
