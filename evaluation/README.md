# evaluation

Evaluación de calidad del reconocimiento (HTR/OCR) y de la extracción de facturas. Las métricas viven en
[`src/invoice_agent/evaluation/metrics.py`](../src/invoice_agent/evaluation/metrics.py). Los experimentos
se ejecutan en Colab (GPU T4) con los notebooks [`01`–`04`](../notebooks/README.md).

> **Cómo leer estos resultados.** Todas las cifras de esta página se obtuvieron en Colab y se copiaron de
> los resúmenes JSON de los notebooks, que no se versionan. Son resultados de un proyecto académico con
> muestras pequeñas, y cada sección indica sus limitaciones. No las cites sin esas salvedades.

## Métricas

- **CER** = `(S + D + I) / N` a nivel de carácter, sobre texto Unicode NFC sin espacios extremos.
  `S`, `D` e `I` son sustituciones, eliminaciones e inserciones, y `N` es la longitud de la referencia.
- **WER**: la misma fórmula, a nivel de palabra. Puede superar 1 cuando la hipótesis inserta muchas
  palabras.
- **Agregación de corpus**: suma de ediciones / suma de longitudes (no un promedio de tasas por línea).
- **IC 95 %**: bootstrap de líneas con 1000 réplicas. Las **diferencias pareadas** (`b − a`) remuestrean
  las mismas líneas para ambos sistemas; un valor negativo significa que `b` mejora.
- **Extracción de documento (DS-03)**: exactitud por campo frente a `answers`. `invoice_number` se compara
  sin espacios y en mayúsculas, `issue_date` en ISO frente a `invoice_date` y `total` con tolerancia 0,01.
  También se mide el % de salidas válidas según [`invoice.json`](../data/schemas/invoice.json), el % con
  `needs_review` y los segundos por documento.

## Partición reproducible

[`splits/catmus_es_v1.json`](splits/catmus_es_v1.json), SHA-256
`62cd0d2de17a8063a6b2b6211e1f08581365f8bb26f186d9a9f18ffaa5900931`, generada por el notebook 01.

- **Contenido:** solo índices y metadatos: shard, fila, partición y SHA-256 del texto y de la imagen. No
  contiene imágenes ni transcripciones; los notebooks 02 y 03 reconstruyen los datos desde el Hub y
  verifican cada fila por hash.
- **Origen:** DS-04 (`CATMuS/modern@a23ea513`), los 2 shards `L<spa>`. De 3230 filas quedan 3165 líneas
  útiles (65 descartadas por no ser manuscritas).
- **Partición:** semilla 42, permutación aleatoria 80/10/10 → `train` 2533, `validation` 316, `test` 316.
- **`leakage_risk: high`.** Todo el subconjunto es un único documento (`shelfmark: nobs_Araucania`), un
  manuscrito en español del **siglo XIX (1850–1881, Araucanía, Chile)**. Con un solo grupo no se puede
  separar por documento, así que líneas de la misma página y la misma mano están en `train` y en `test`.

## Evaluador reproducible de DS-03

[`invoice_agent.evaluation.ds03`](../src/invoice_agent/evaluation/ds03.py) sustituye la celda del notebook
03 por un comando versionado. No usa GPU ni Colab y puede correr en local o como Job en Azure.

```bash
# Plan y verificación de datos (solo descarga metadata.jsonl)
python -m invoice_agent.evaluation.ds03 --split dev --dry-run
# Iterar en dev: 3 repeticiones para medir la variación del LLM
python -m invoice_agent.evaluation.ds03 --split dev --runs 3 \
    --variants regex,hybrid,vlm_agent,vlm_agent_xcheck
# Reportar una sola vez, al final, en test
python -m invoice_agent.evaluation.ds03 --split test --variants hybrid,vlm_agent_xcheck
```

- **Partición fija.** El archivo es [`splits/ds03_v1.json`](splits/ds03_v1.json), con huella canónica
  `83f24c4502a5…` (`SPLIT_SHA256`). Contiene solo `doc_id`, categoría y SHA-256, sin datos.
  - `dev`: los mismos 20 documentos del notebook 03 (semilla 42), reconstruidos con el mismo código.
  - `test`: las otras 137 facturas de una página.
  - **Los 8 manuscritos están en `dev`**, así que `test` no mide escritura a mano.
  - `dev` ya se usó para diseñar M3 y la ruta VLM. Las cifras de `test` son las únicas sin ese sesgo.
- **Fuentes.**
  - `--source hub`: revisión `446bab08` del Hub.
  - `--source local:DIR`: un espejo local.
  - `--source blob`: la copia en `raw/DS-03/<rev>/original/`, con identidad administrada. Solo funciona
    dentro de Azure por el firewall de la cuenta.
  - Cada documento se verifica por SHA-256. Si falta el archivo de partición, por ejemplo en la imagen
    Docker, se reconstruye y se exige la misma huella.
- **Variantes.** Todas comparten la misma caché OCR/TrOCR, así que las diferencias vienen solo del
  extractor.
  - `regex`: sin LLM.
  - `hybrid`: agente LLM solo texto (M3).
  - `hybrid_xcheck`: `hybrid` con verificación cruzada.
  - `vlm_agent`: agente con la imagen de la página.
  - `vlm_agent_xcheck`: `vlm_agent` con verificación cruzada.
  - `vlm_agent_xcheck_crop`: `vlm_agent_xcheck` con 1 reintento visual por recorte de los campos
    sin respaldo. Las demás variantes fijan `max_crop_retries=0` para reproducir sus cifras.
  - `vlm_direct`: una llamada VLM sin OCR.
  - El LLM y los motores se configuran con las mismas variables de entorno que la app web (`FOUNDRY_*`,
    `HF_HUB_REPO`, `E01_REVISION`).
- **Reglas de puntuación.** Las [oficiales del benchmark](../src/invoice_agent/evaluation/ds03_scoring.py),
  reimplementadas sin ejecutar su código:
  - dinero exacto al centavo;
  - un número de factura no impreso solo cuenta como correcto si se deja vacío;
  - solo se puntúan los campos de `expected.scored`.

  Las reglas M3 (banda de 0,01) se informan aparte para comparar con la tabla de la sección 3.
- **Salidas** en `evaluation/outputs/ds03/<split>-<fecha>/` (no versionado):
  - `records.jsonl`: una fila por documento, variante y repetición;
  - `summary.json` y `summary.md`: exactitud por campo con IC 95 % por documento, auto-aceptación,
    precisión de lo auto-aceptado, errores silenciosos, latencia, llamadas y tokens, estabilidad entre
    repeticiones y comparación pareada contra la primera variante (bootstrap y McNemar exacto).
  - No se guardan imágenes, texto OCR completo ni secretos.

## Resultados

### 1. HTR: E00 frente a E01 (CATMuS-es, `test`, n = 316)

Notebooks 01 y 02, con `num_beams=4` y la partición anterior.

- **E00:** `microsoft/trocr-base-handwritten@eaacaf452b06`, sin ajuste.
- **E01:** fine-tuning de E00 sobre `train` con los hiperparámetros del notebook 02. Publicado en un repo
  privado de HF Hub, revisión `0f2679ecf7ab2322d4561b4d5f0798ebeecac91f`.

| Modelo | CER [IC 95 %] | WER [IC 95 %] |
| --- | --- | --- |
| E00 (base) | 0.712450 [0.6956, 0.7282] | 1.088221 [1.0669, 1.1113] |
| E01 | 0.116023 [0.1043, 0.1287] | 0.324770 [0.2997, 0.3520] |
| **E01 − E00 (pareado)** | **−0.596427** [−0.6125, −0.5793] | **−0.763451** [−0.7935, −0.7310] |

- **Reproducibilidad del checkpoint.** Al recargar E01 desde HF Hub, los 481 tensores coinciden 481/481
  con los guardados. El CER recalculado es 0.116661, frente a 0.116023 en la evaluación original.
- **Control de fuga por texto.** 34 de las 316 líneas de `test` tienen un texto idéntico en
  `train`/`validation`; ahí E01 logra CER 0.0818. En las 282 líneas inéditas logra 0.1171. La mejora no se
  explica por los textos repetidos, pero sigue habiendo fuga de **mano y documento**, que este control no
  mide.
- **Caracteres especiales** (aciertos alineados / ocurrencias en la referencia). E00 acierta 0 en todos.
  E01: `ñ` 10/14, `á` 13/26, `í` 10/29, `é` 3/16, `ó` 1/13, `ú` 2/6. Las tildes siguen siendo el punto
  débil.

> **Alcance.** E01 se ajustó y evaluó sobre un único manuscrito del siglo XIX. Mide la adaptación a esa
> mano y época, **no** la generalización a recibos o facturas manuscritas modernas. No hay un conjunto
> manuscrito moderno en español con transcripciones para comprobarlo: DS-02 no tiene transcripciones, ver
> el [catálogo](../data/catalog/datasets.yaml).

### 2. Nivel de línea: 6 modos (N4A, commit `b2816ef`)

Notebook 03. El set mixto combina las 316 líneas manuscritas de `test` (*hw*) con las mismas frases
renderizadas como impreso sintético (*pr*). La política relee con E01 cuando la confianza del OCR es menor
que 0.75 o el texto sale vacío. El oráculo elige, por muestra, el motor de menor CER. En las tablas,
«ruteo» es el % de muestras enviadas a la familia de motor correcta y «oráculo» el % que coincide con la
elección del oráculo.

**Tabla A: subconjunto del agente (n = 60: 30 hw + 30 pr; cada línea llama al LLM)**

| Modo | CER | CER hw / pr | Ruteo | Oráculo | Latencia/línea |
| --- | --- | --- | --- | --- | --- |
| 1. RapidOCR | 0.5429 | 0.9947 / 0.0767 | — | — | 341 ms |
| 2. TrOCR-base (E00) | 0.3928 | 0.7204 / 0.0548 | — | — | 572 ms |
| 3. TrOCR-E01 | 0.0674 | 0.1088 / 0.0247 | — | — | 704 ms |
| 4. Política de umbral | 0.0683 | — | 90.0 % | 91.7 % | 734 ms |
| 5. Agente LLM | 0.0683 | — | 90.0 % | 91.7 % | 12 941 ms |
| 6. Oráculo | 0.0616 | — | — | — | — |

**Tabla B: set completo (n = 632; el modo 5 no se ejecuta por costo)**

| Modo | CER | Ruteo | Oráculo | Latencia/línea |
| --- | --- | --- | --- | --- |
| 1. RapidOCR | 0.5417 | — | — | 399 ms |
| 2. TrOCR-base (E00) | 0.3857 | — | — | 554 ms |
| 3. TrOCR-E01 | 0.0700 | — | — | 700 ms |
| 4. Política de umbral | 0.0721 | 87.8 % | 90.8 % | 805 ms |
| 6. Oráculo | 0.0629 | — | — | — |

**Diferencias pareadas de CER (`b − a`, IC 95 %)**

| Comparación | Δ CER | Lectura |
| --- | --- | --- |
| Agente − política (n = 60) | 0.0000 [0.0000, 0.0000] | 60/60 salidas idénticas, con 18× más latencia |
| Política − E01 | +0.0021 [−0.0032, +0.0075] | No concluyente: el IC incluye 0 |
| Política − OCR | −0.4696 [−0.5083, −0.4315] | La política mejora mucho sobre OCR solo |
| E01 − E00 (manuscrito) | −0.5978 [−0.6150, −0.5805] | Coherente con la sección 1 (aquí se mide con `TrOCREngine`) |

**Conclusión de línea.** En una línea aislada, el LLM no aporta nada sobre la política determinista: elige
lo mismo, 18 veces más lento y con costo por llamada. El impreso es sintético (fuentes DejaVu sobre fondo
limpio), así que el % de ruteo sobre impreso real puede ser menor.

### 3. Nivel de documento: DS-03, antes y después de M3

Notebook 03 sobre 20 facturas de una página de DS-03 (8 manuscritas), con selección reproducible (semilla
42) e integridad verificada por SHA-256. Se comparan dos commits:

- **Antes:** `b2816ef`.
- **Después de M3:** `f496b7d`. Este micro-fix añade el esquema explícito en el prompt, la limpieza de
  `null`, regex en el respaldo y `timeout=90 s` con `reasoning_effort="low"`. Además marca con
  `needs_review` las facturas sin campos clave.

**Agente LLM (`gpt-5-mini` en Foundry), 20 documentos**

| Métrica | Antes (`b2816ef`) | Después (`f496b7d`) |
| --- | --- | --- |
| `invoice_number` exacto | 5.0 % | 90.0 % |
| `issue_date` exacto | 0.0 % | 85.0 % |
| `total` exacto | 0.0 % | 95.0 % |
| Salida válida según el esquema | 100 % | 100 % |
| `needs_review` | 75.0 % | 5.0 % |
| Segundos por documento | 36.14 | 16.30 |
| Respaldos | 13 `validation_retry_exhausted` + 2 `llm_error` | 1 `invalid_llm_output` (`llm_error`: 0) |

Después de M3, 16 de los 20 documentos tienen los 3 campos exactos.

**Agente LLM, solo las 8 manuscritas**

| Métrica | Antes | Después |
| --- | --- | --- |
| `invoice_number` / `issue_date` / `total` | 0.0 % / 0.0 % / 0.0 % | 87.5 % / 62.5 % / 87.5 % |
| `needs_review` | 62.5 % | 12.5 % |
| Segundos por documento | 39.90 | 20.32 |

**Sin LLM (respaldo determinista), 20 documentos**

| Métrica | Antes | Después |
| --- | --- | --- |
| `invoice_number` / `issue_date` / `total` | 0.0 % / 0.0 % / 0.0 % | 35.0 % / 45.0 % / 10.0 % |
| `needs_review` | 100 % | 100 % |
| Segundos por documento | 5.23 | 5.58 |

En las 8 manuscritas, el respaldo después de M3 logra 0.0 % / 50.0 % / 0.0 % en 5.57 s por documento.

Antes de M3, el «100 % válido» era engañoso. El respaldo emitía una factura mínima (solo `document_id`,
`document_type` y `extraction`) que cumple el esquema pero no extrae nada.

**Salvedades metodológicas (obligatorias al citar estas cifras)**

1. **Errores silenciosos.** De los 4 documentos con algún campo incorrecto después de M3, 3 salieron con
   `needs_review=False`. Solo uno, `poor-6`, quedó marcado, y lo detectó la validación aritmética. La
   validación no detecta un valor bien formado pero equivocado.
2. **Diseño sobre la misma muestra.** M3 se diseñó después de inspeccionar los fallos de estas mismas 20
   facturas. No hay un conjunto de prueba independiente, así que la mejora está sesgada a favor y es
   probable que se reduzca en documentos nuevos.
3. **Cambios confundidos.** Entre los dos commits cambian a la vez el prompt, la definición de
   `needs_review` (ahora también se activa si faltan campos clave), el `timeout` (30 → 90 s) y
   `reasoning_effort`. No se puede atribuir la mejora a un solo cambio, y el `needs_review` de antes y el de
   después no miden exactamente lo mismo.
4. **Muestra pequeña y sintética.** Son 20 documentos (8 manuscritos) de un benchmark sintético,
   mayormente en inglés y con formatos europeos, publicado por el proveedor de un producto (ver el
   catálogo). Con n = 20, cada documento vale 5 puntos porcentuales, y aquí no se reportan IC.

### 4. Demo Gradio (N5A, `share=False`)

Verificada en vivo en Colab con el notebook 04 (sin enlace público y con `trust_remote_code=False`):

- **Pestaña «Factura / Documento»** con el documento DS-03 `average-3` y la factura ficticia en español
  generada con PIL. Muestra las regiones con su motor (OCR/E01/E00), el `invoice.json` y la validación.
  - **Hallazgo menor:** en la factura ficticia, el LLM rellenó `source_dataset_id: "DS-03"`, que no
    corresponde a ese documento. Lo más probable es que lo copiara del ejemplo `(ej. "DS-03")` del
    `_SYSTEM_PROMPT` de M3. Queda pendiente quitar ese ejemplo o pedir que el campo se omita si no viene
    en la entrada (cambio en `src/`, fuera de N5B).
  - Se observaron algunas lecturas secundarias dudosas.
- **Pestaña «Comparativa E00 vs E01»** con 4 líneas de `test` de CATMuS-es.

La demo es cualitativa y no se usa como evidencia cuantitativa.

## Conclusión

- **Arquitectura recomendada:** política determinista de umbral a nivel de línea y LLM solo a nivel de
  documento completo.
- **Línea:** la política iguala al agente LLM (60/60) a 1/18 de la latencia y no se distingue de E01 solo
  (Δ no concluyente).
- **Documento:** el LLM aporta la estructuración en `invoice.json`. Después de M3 logra 90/85/95 % en los
  campos clave, frente a 35/45/10 % del respaldo determinista, con las salvedades de la sección 3.
- **E01:** mejora mucho sobre E00 en CATMuS-es, pero esa evidencia se limita a un manuscrito del siglo
  XIX.

## Salidas

Las salidas generadas se escriben en `evaluation/outputs/` (predicciones y trazas, sin imágenes) y en
`evaluation/results/` (resúmenes JSON, CSV y PNG). Git las ignora. Solo se versiona
`splits/catmus_es_v1.json`.
