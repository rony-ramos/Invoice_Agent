# data/pipelines

Documentación de los pipelines de datos.

> **Estado: implementado y probado localmente; NO desplegado ni ejecutado contra datos reales.** No se ha importado ningún dataset.
> El código está en [`src/invoice_agent/ingestion`](../../src/invoice_agent/ingestion) y se ejecutará como **Azure Container Apps Job**
> (ver [docs/architecture/azure-data-platform.md](../../docs/architecture/azure-data-platform.md)).

## 1. Ingesta

Descarga controlada de los datasets del catálogo ([`../catalog/datasets.yaml`](../catalog/datasets.yaml): DS-02, DS-03, DS-04 y DS-06)
**directamente a Azure Blob**, sin pasar por el disco local.

### Modos

| Modo     | Qué hace                                                                                                       |
| -------- | -------------------------------------------------------------------------------------------------------------- |
| `selfcheck` | Valida la configuración del entorno (sin red). Es el comando por defecto de la imagen.                       |
| `plan`   | Consulta **solo metadatos**, estima archivos y bytes y guarda `artifacts/ingestion/<DS>/<run>/plan.json`. Funciona con el catálogo sin fijar. |
| `ingest` | Descarga y almacena. **Exige** revisión/versión exacta fijada en el catálogo (`NotPinnedError` si no).         |

```powershell
python -m invoice_agent.ingestion plan   --dataset DS-04
python -m invoice_agent.ingestion ingest --dataset DS-04
```

El job usa `INGEST_MODE=plan` por defecto. El dataset llega por `--dataset` o `INGEST_DATASET_ID`.

### Flujo seguro de un dataset

1. **Plan** → revisar el informe (tamaño, archivos omitidos, metadatos declarados, notas).
2. Verificar a mano en la fuente (licencia, idioma, escritura humana/sintética, anotaciones) y fijar en el catálogo, mediante
   Pull Request: HF `source.revision` = SHA de commit de 40 hex; Roboflow `source.version` (entero) y `source.export_format`.
3. **Ingest** → originales a `raw`, derivados a `curated`, manifiesto versionado de procedencia.
4. Revisar el manifiesto y actualizar los campos `pending_verification` con evidencia.

### Disposición de blobs

```text
raw/         <DS>/<rev>/original/<ruta>                      originales inmutables (nunca se sobrescriben)
raw/         <DS>/<rev>/_provenance/<run>.manifest.json      manifiesto de la ejecución
curated/     <DS>/<rev>/extracted/<sha256[:16]>/<miembro>    contenido de ZIP (validado)
curated/     <DS>/<rev>/splits/split-v1-<semilla>.json       particiones reproducibles
annotations/ <DS>/<rev>/spanish_filter.v1.json               índice derivado del filtro de español
artifacts/   ingestion/<DS>/<run>/plan.json | manifest.partial.json
```

`benchmark` no recibe escrituras de la ingesta.

### Controles

| Riesgo                                   | Control                                                                                              |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Ejecución de código del repositorio      | `trust_remote_code=False` fijo; no se usa la librería `datasets`; `.py`, `.sh`, `.exe`… se omiten y se registran |
| Versiones cambiantes                     | SHA de commit exacto (HF) y versión+formato (Roboflow); el SHA resuelto debe coincidir con el fijado |
| SSRF / dominios inesperados              | Allowlist exacta o `*.sufijo`, solo `https`, sin credenciales ni IP literal, hosts que resuelven a IP no pública rechazados; se revalida en **cada** redirección |
| TLS / interceptación                     | `verify=True`, sin proxies del entorno, `Accept-Encoding: identity`                                  |
| Filtración de tokens                     | Solo por cabecera `Authorization`, solo a hosts aprobados; nunca en la URL ni en argumentos de CLI   |
| Zip Slip, traversal, symlinks, cifrados  | Rutas validadas segmento a segmento; nada se escribe fuera del prefijo; colisiones de nombres rechazadas |
| Bombas de descompresión                  | Límites de miembros, bytes por miembro y totales, ratio de compresión y bytes entregados vs. declarados |
| Imágenes maliciosas                      | Validación con Pillow, formatos permitidos, tope de píxeles *antes* de decodificar                   |
| Corrupción / manipulación                | SHA-256 (y Content-MD5 por bloque) verificados **antes** de confirmar el blob; el hash esperado de la fuente se compara cuando existe |
| Sobrescritura / carreras                 | `If-None-Match: *` al confirmar; un original existente no se vuelve a descargar (idempotencia)       |
| Credenciales de Storage                  | Solo Managed Identity; `AZURE_STORAGE_KEY`, cadenas de conexión o SAS en el entorno impiden el arranque |
| Datos personales                         | Detección por regex (correo, teléfono, tarjeta con Luhn, IBAN) que **solo cuenta**; nunca guarda el texto. Las imágenes quedan `not_assessed` |
| Datos inventados                         | Sin anotaciones o transcripciones adaptadas no se infiere nada: las secciones quedan `pending_verification` |

### Análisis (cuando existe un adaptador de anotaciones por dataset)

Un adaptador (pendiente, depende de la verificación de cada dataset) entrega `Record`s normalizados; entonces el pipeline calcula:

- **Idioma con evidencia** (`stopword_profile_v1`): etiqueta, puntaje, margen y conteos. Es heurístico y se rotula `heuristic_unverified`;
  los correos y URL se ignoran. No certifica el idioma de un dataset.
- **Filtro de español** (DS-04 y DS-06): decide `include`/`exclude`/`review` y escribe un **índice derivado**; no borra ni modifica originales.
  Excluir exige evidencia fuerte (o idioma declarado no español); lo dudoso va a `review`.
- **Escritura humana vs. sintética**: viene del catálogo (`writing_origin`), nunca se infiere; DS-06 es sintético y no debe mezclarse con humano en evaluación.
- **Particiones reproducibles** (hash con semilla): respetan la partición oficial si existe; con identificadores de escritor *fiables* agrupan por
  escritor (sin fuga); sin ellos el riesgo de fuga se declara `unknown`.
- **Duplicados exactos** por SHA-256 (los casi-duplicados quedan fuera de alcance).

### Manifiesto

Esquema: [`../schemas/manifest.json`](../schemas/manifest.json) (JSON Schema 2020-12). Incluye procedencia (revisión, URL, archivos omitidos y por qué),
hashes y tamaños por archivo, límites aplicados, duplicados, y las secciones de análisis. Los campos no verificados (licencia, idioma, tamaño…)
se copian del catálogo como `pending_verification`.

### Variables de entorno

| Variable                                        | Descripción                                                     |
| ----------------------------------------------- | --------------------------------------------------------------- |
| `AZURE_STORAGE_ACCOUNT_NAME`, `AZURE_CLIENT_ID` | Cuenta y Managed Identity (sin claves)                          |
| `AZURE_STORAGE_CONTAINER_{RAW,CURATED,ANNOTATIONS,ARTIFACTS}` | Nombres de contenedor                       |
| `INGEST_ALLOWED_DOMAINS`                        | Allowlist de dominios (obligatoria)                             |
| `INGEST_MODE`, `INGEST_DATASET_ID`, `INGEST_RUN_ID` | Modo, dataset y identificador de ejecución                  |
| `INGEST_MAX_BYTES_PER_DATASET`, `INGEST_MAX_FILE_BYTES`, `INGEST_MAX_FILES`, `INGEST_MAX_IMAGE_PIXELS`, `INGEST_MAX_IMAGE_BYTES` | Límites |
| `INGEST_CATALOG_PATH`, `INGEST_EXTRACT_ARCHIVES` | Catálogo y extracción de ZIP                                    |
| `ROBOFLOW_API_KEY`, `HF_TOKEN`                  | Secretos **inyectados desde Key Vault**; nunca en archivos ni argumentos |

### Códigos de salida

`0` correcto · `2` configuración/no fijado · `3` seguridad · `4` límite superado · `5` integridad, validación o fuente · `1` inesperado.

### Decisión abierta: autenticación de Roboflow

Se asume `Authorization: Bearer` y `export.link` (contrato **sin verificar**). La política prohíbe secretos en la URL; el adaptador no implementa ese
respaldo. Si la ejecución `plan` demuestra que la API exige `api_key` en la query, hace falta una **excepción aprobada y documentada** (o descargar el
dataset por otro medio aprobado) antes de ingerir DS-02.

### Pruebas

```powershell
python -m pytest tests/unit/ingestion tests/unit/infra
```

Usan dobles en memoria: sin red, sin Azure y sin escribir en disco.

## 2. Otros pipelines (planificados)

2. **Normalización** a los esquemas de [`../schemas/`](../schemas/) (requiere los adaptadores por dataset).
3. **Evaluación** CER/WER y ajuste fino (fuera de esta fase).

Los datos que produzca cualquier pipeline no se versionan.
