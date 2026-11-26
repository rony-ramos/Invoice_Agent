# Invoice Agent

Agente inteligente para procesar **facturas, recibos y formularios**, tanto
impresos como manuscritos, y convertirlos en datos estructurados y validados.

> **Estado del proyecto:**
>
> - **Plataforma de datos:** desplegada en Azure `dev`, con DS-03, DS-04 y DS-06 importados como bytes
>   originales.
> - **Agente ML-first:** implementado en `src/invoice_agent/agent/`. Combina OCR (RapidOCR), HTR (TrOCR
>   E00/E01), una política de umbral, un LLM (`gpt-5-mini` en Azure AI Foundry) y validación contra
>   `invoice.json`.
> - **Evaluación:** hecha en Colab (GPU T4). Resultados y limitaciones en
>   [`evaluation/README.md`](evaluation/README.md).
>
> Es un proyecto académico evaluado sobre muestras pequeñas. Las cifras no prueban generalización a
> facturas o recibos reales.

## Introducción

### Objetivo

Reconocer y extraer información de documentos de facturación combinando
motores de OCR, reconocimiento de escritura manuscrita (HTR) y modelos de
visión-lenguaje (VLM), con un agente que decide qué motor usar en cada caso, y
medir la calidad con métricas CER/WER.

### Alcance

**Implementado y evaluado:**

- Documentos impresos y manuscritos (imagen o PDF, página 1) → `invoice.json` validado.
- OCR de regiones con RapidOCR, relectura de manuscrito con TrOCR-E01 (ajustado con CATMuS-es) y una
  política de umbral que decide qué regiones releer.
- Un agente LLM con tool-calling que estructura el documento, y un respaldo determinista cuando no hay LLM o
  este falla.
- Validación de esquema, aritmética y fechas, con marca `needs_review`.
- Evaluación con CER/WER (IC por bootstrap y diferencias pareadas) y exactitud de campos en DS-03.

**Fuera del alcance:** VLM, Roboflow en el flujo de inferencia, Azure ML o endpoints propios y
facturas reales con datos personales.

**Línea experimental futura:** modelos de difusión (Diffusion Models).

## Arquitectura

La plataforma de datos de Azure (desplegada) guarda copias con procedencia verificada. El entrenamiento,
la evaluación y la demo corren en Colab y descargan los datos desde HF Hub con revisiones fijadas. E01 se
publica en un repo privado de HF Hub. No se versionan datasets, imágenes, checkpoints, pesos ni secretos.

```text
 Documento (imagen / PDF)
          │
          ▼
 ocr_document (RapidOCR) ──► regiones + confianza
          │
          ├── política de umbral (0.75) ──► read_handwritten (TrOCR-E01) en regiones dudosas
          │
          ▼
 LLM gpt-5-mini (Foundry, tool-calling) ──► invoice.json ──► validate_invoice
          │  sin LLM / error / reintento agotado                (esquema + aritmética)
          ▼
 respaldo determinista (regex) ─────────────────────────► needs_review = True
```

**Conclusión central:** en cada línea basta la política determinista, que iguala al LLM con 1/18 de la
latencia. El LLM aporta en el documento completo, donde estructura los campos. Detalles en
[docs/architecture/README.md](docs/architecture/README.md).

## Resultados principales

Resumen; el detalle, los IC y las salvedades están en [`evaluation/README.md`](evaluation/README.md).

| Experimento | Resultado | Limitación principal |
| --- | --- | --- |
| HTR E00 → E01 (CATMuS-es, n = 316) | CER 0.712 → 0.116 (Δ −0.596 [−0.613, −0.579]) | Un solo manuscrito del siglo XIX, `leakage_risk: high` |
| Línea, política frente a agente LLM (n = 60) | CER 0.0683 en ambos, 60/60 idénticos; 734 ms frente a 12 941 ms | Impreso sintético |
| DS-03, agente LLM antes → después de M3 (n = 20) | `invoice_number` 5 → 90 %, `issue_date` 0 → 85 %, `total` 0 → 95 % | M3 se diseñó sobre esas 20 facturas; 3 de los 4 errores sin `needs_review` |

## Componentes

| Componente                        | Ubicación                                  | Estado                        |
| --------------------------------- | ------------------------------------------ | ----------------------------- |
| Agente (`InvoiceAgent`, herramientas, respaldo) | `src/invoice_agent/agent/agent.py`, `tools.py` | **Implementado** y evaluado |
| Motores OCR (RapidOCR/EasyOCR) y HTR (TrOCR) | `src/invoice_agent/agent/engines.py`  | **Implementado**              |
| Política de umbral (`route_line`) | `src/invoice_agent/agent/policy.py`        | **Implementado**              |
| Cliente LLM (Foundry `gpt-5-mini`) | `src/invoice_agent/agent/llm.py`          | **Implementado**              |
| Validación (esquema + aritmética) | `src/invoice_agent/agent/validate.py`      | **Implementado**              |
| Métricas CER/WER y bootstrap      | `src/invoice_agent/evaluation/metrics.py`  | **Implementado**              |
| Fine-tuning E01 y evaluación      | `notebooks/`, `evaluation/`                | **Ejecutado** en Colab T4; resultados en `evaluation/README.md` |
| VLM (Foundry y Roboflow)          | —                                          | No implementado (fuera del alcance) |
| Diffusion Models                  | —                                          | Línea experimental futura     |
| Infraestructura Azure (Bicep)     | `infra/bicep`                              | **Desplegado en `dev`** (etapas 1 a 3); candado, presupuesto y secretos pendientes |
| Pipeline de ingesta de datasets   | `src/invoice_agent/ingestion`, `data/pipelines` | **Ejecutado en Azure**: DS-03, DS-04 y DS-06 importados como bytes originales; DS-02 bloqueado |
| Estructura del repositorio y configuración | raíz, `.vscode/`, `.azure/`        | **Implementado**              |
| Catálogo de datasets y esquemas JSON | `data/catalog`, `data/schemas`          | **Implementado** (borrador)   |

## Datasets candidatos

Catálogo en [`data/catalog/datasets.yaml`](data/catalog/datasets.yaml). DS-03,
DS-04 y DS-06 se importaron el 2026-11-24 como bytes originales (contenedor `raw`,
commit fijado, sin datos en Git). Importar no es verificar: lo que no figura como
verificado en el catálogo sigue **pendiente de revisión humana**.

| ID    | Dataset                      | Fuente                                                                                  | Estado y notas                                     |
| ----- | ---------------------------- | --------------------------------------------------------------------------------------- | -------------------------------------------------- |
| DS-02 | Handwritten Receipts         | [Roboflow Universe](https://universe.roboflow.com/shadow-kolqs/handwritten-receipts-5dm3c) | **Bloqueado, no usado.** v1 verificada: CC BY 4.0, 1096 imágenes (train 1050 aumentadas desde 350, valid 29, test 17), COCO con 2 clases (`Store Name`, `Total`), **sin transcripciones**, principalmente en inglés |
| DS-03 | Invoice Extraction Benchmark | [Hugging Face](https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark)   | Importado: 372 archivos, 35,5 MiB; corpus sintético mayormente en inglés. Se usaron 20 facturas (8 manuscritas) para evaluar documentos |
| DS-04 | CATMuS/modern                | [Hugging Face](https://huggingface.co/datasets/CATMuS/modern)                           | Importado: 4 de 213 archivos (shards `L<spa>` de `train`), 554 MiB. Verificado: 3165 líneas útiles de un único manuscrito en español del siglo XIX (1850–1881, Chile), `leakage_risk: high`; base de E01 |
| DS-06 | OpenHand-Synth               | [Hugging Face](https://huggingface.co/datasets/to-be/OpenHand-Synth)                    | Importado: 48 archivos, 8,16 GiB; escritura sintética; licencias de los textos fuente por revisar |

## Estructura del repositorio

```text
Invoice_Agent/
├── README.md, CONTRIBUTING.md        Documentación general
├── pyproject.toml                    Metadatos, Ruff y Pytest
├── .env.example                      Plantilla de variables (sin secretos)
├── .vscode/extensions.json           Extensiones recomendadas
├── .azure/                           Configuración local de Azure (no versionada)
├── src/invoice_agent/                Paquete Python: agent/, evaluation/, ingestion/
├── data/                             Catálogo, esquemas y pipelines (sin datos)
├── evaluation/                       Resultados verificados y partición splits/catmus_es_v1.json
├── tests/                            Pruebas unitarias e integración
├── infra/                            Infraestructura como código (Bicep, desplegada en dev)
├── requirements/                     Lock con hashes de la imagen de ingesta
├── Dockerfile                        Imagen del job de ingesta (solo código)
├── docs/                             Arquitectura, datasets, desarrollo, operaciones
└── notebooks/                        Notebooks 01-04 de Colab (sin salidas)
```

## Preparación del entorno

Requisitos: Python 3.11 o 3.12 (se recomienda 3.12; ver `.python-version`) y Git. En PowerShell, desde la raíz del
repositorio:

```powershell
py -3.12 -m venv .venv    # o 3.11; evita 3.13+ por ahora
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Completa `.env` solo en tu equipo; está excluido de Git. Nunca escribas
credenciales en `.env.example`. Se recomiendan las extensiones listadas en
[`.vscode/extensions.json`](.vscode/extensions.json). Más detalles en
[docs/development/README.md](docs/development/README.md).

### Compilar y probar

```powershell
ruff check .
pytest
```

Hay pruebas unitarias del agente y la validación (`tests/unit/agent`, con motores
y LLM simulados), del pipeline de ingesta y de la política de seguridad de las
plantillas Bicep (`tests/unit/ingestion`, `tests/unit/infra`). No usan red, Azure
ni GPU. El extra `dev` incluye las dependencias que necesitan.

## Colaboración

- Trabaja en ramas cortas a partir de `main` y abre un Pull Request en Azure
  DevOps.
- **No subas datasets, imágenes de documentos, checkpoints, pesos de modelos ni
  secretos.**
- Lee [CONTRIBUTING.md](CONTRIBUTING.md) para las convenciones de ramas,
  commits y revisión.

Licencia: pendiente de definir.
