# Invoice Agent

Agente inteligente para procesar **facturas, recibos y formularios**, tanto
impresos como manuscritos, y convertirlos en datos estructurados y validados.

> **Estado del proyecto:** estructura inicial más la **preparación** de la
> plataforma de datos: plantillas Bicep y un pipeline de ingesta, probados
> localmente. **No hay recursos desplegados en Azure ni datasets importados**, y
> la lógica funcional del agente (OCR, HTR, VLM, decisión) aún no existe. Todo lo
> descrito como "planificado" es una intención de diseño, no una funcionalidad
> disponible.

## Introducción

### Objetivo

Reconocer y extraer información de documentos de facturación combinando
motores de OCR, reconocimiento de escritura manuscrita (HTR) y modelos de
visión-lenguaje (VLM), con un agente que decide qué motor usar en cada caso, y
medir la calidad con métricas CER/WER.

### Alcance

**Dentro del alcance (previsto):**

- Documentos impresos y manuscritos: facturas, recibos y formularios.
- Selección de motor por parte de un agente de decisión.
- Normalización de texto (NLP) y validación de los campos extraídos.
- Evaluación con CER/WER y experimentos de fine-tuning.

**Línea experimental futura:** modelos de difusión (Diffusion Models).

**Fuera del alcance de esta etapa:** implementar la lógica funcional, desplegar
infraestructura en Azure, importar datasets y entrenar modelos.

## Arquitectura prevista

Azure será la plataforma de datos, inferencia y procesamiento remoto. El
equipo local es una estación de desarrollo y administración; no se versionan
datasets, imágenes, checkpoints, pesos de modelos ni secretos.

```text
 Documento (imagen / PDF)
          │
          ▼
 ┌──────────────────┐     ┌──────────────┐     ┌─────────────────────────────┐
 │ Agente de decisión│───►│ Model router │───►│ Adaptadores                  │
 │  + orquestación   │     └──────────────┘     │  · OCR  (PaddleOCR y otros) │
 └──────────────────┘                           │  · HTR  (TrOCR)             │
          │                                      │  · VLM  (Foundry, Roboflow) │
          │                                      └─────────────────────────────┘
          ▼
 Normalización NLP ──► Validación ──► Salida estructurada (JSON)
                                              │
                                              ▼
                                  Evaluación (CER / WER)
```

Detalles en [docs/architecture/README.md](docs/architecture/README.md).

## Componentes

| Componente                        | Ubicación                                  | Estado                        |
| --------------------------------- | ------------------------------------------ | ----------------------------- |
| Agente de decisión                | `src/invoice_agent/agent`                  | Planificado                   |
| Orquestación                      | `src/invoice_agent/orchestration`          | Planificado                   |
| Model router                      | `src/invoice_agent/model_router`           | Planificado                   |
| Adaptadores (OCR/HTR/VLM)         | `src/invoice_agent/adapters`               | Planificado                   |
| OCR (PaddleOCR y otros)           | `src/invoice_agent/ocr`                    | Planificado                   |
| HTR (TrOCR)                       | `src/invoice_agent/htr`                    | Planificado                   |
| VLM (Foundry y Roboflow)          | `src/invoice_agent/adapters`               | Planificado                   |
| Extracción y normalización NLP    | `src/invoice_agent/extraction`             | Planificado                   |
| Validación                        | `src/invoice_agent/validation`             | Planificado                   |
| Almacenamiento                    | `src/invoice_agent/storage`                | Planificado                   |
| Evaluación CER/WER                | `evaluation/`                              | Planificado                   |
| Experimentos de fine-tuning       | —                                          | Planificado                   |
| Diffusion Models                  | —                                          | Línea experimental futura     |
| Infraestructura Azure (Bicep)     | `infra/bicep`                              | **Desplegado en `dev`** (etapas 1 a 3); candado, presupuesto y secretos pendientes |
| Pipeline de ingesta de datasets   | `src/invoice_agent/ingestion`, `data/pipelines` | **Ejecutado en Azure**: DS-03, DS-04 y DS-06 importados como bytes originales; DS-02 bloqueado |
| Estructura del repositorio y configuración | raíz, `.vscode/`, `.azure/`        | **Implementado**              |
| Catálogo de datasets y esquemas JSON | `data/catalog`, `data/schemas`          | **Implementado** (borrador)   |

## Datasets candidatos

Catálogo en [`data/catalog/datasets.yaml`](data/catalog/datasets.yaml). DS-03,
DS-04 y DS-06 se importaron el 2026-11-24 como bytes originales (contenedor `raw`,
commit fijado, sin datos en Git). Importar no es verificar: idioma, origen de la
escritura, anotaciones, calidad y PII siguen **pendientes de revisión humana**.

| ID    | Dataset                      | Fuente                                                                                  | Estado y notas                                     |
| ----- | ---------------------------- | --------------------------------------------------------------------------------------- | -------------------------------------------------- |
| DS-02 | Handwritten Receipts         | [Roboflow Universe](https://universe.roboflow.com/shadow-kolqs/handwritten-receipts-5dm3c) | **Bloqueado** (sin secretos ni versión de exportación fijada); sin verificar |
| DS-03 | Invoice Extraction Benchmark | [Hugging Face](https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark)   | Importado: 372 archivos, 35,5 MiB; ficha declara corpus sintético en inglés |
| DS-04 | CATMuS/modern                | [Hugging Face](https://huggingface.co/datasets/CATMuS/modern)                           | Importado: 4 de 213 archivos (shards `L<spa>` de `train`), 554 MiB; idioma del contenido sin verificar |
| DS-06 | OpenHand-Synth               | [Hugging Face](https://huggingface.co/datasets/to-be/OpenHand-Synth)                    | Importado: 48 archivos, 8,16 GiB; escritura sintética; licencias de los textos fuente por revisar |

## Estructura del repositorio

```text
Invoice_Agent/
├── README.md, CONTRIBUTING.md        Documentación general
├── pyproject.toml                    Metadatos, Ruff y Pytest
├── .env.example                      Plantilla de variables (sin secretos)
├── .vscode/extensions.json           Extensiones recomendadas
├── .azure/                           Configuración local de Azure (no versionada)
├── src/invoice_agent/                Paquete Python (subpaquetes planificados)
├── data/                             Catálogo, esquemas y pipelines (sin datos)
├── evaluation/                       Evaluación CER/WER (planificada)
├── tests/                            Pruebas unitarias e integración
├── infra/                            Infraestructura como código (Bicep, desplegada en dev)
├── requirements/                     Lock con hashes de la imagen de ingesta
├── Dockerfile                        Imagen del job de ingesta (solo código)
├── docs/                             Arquitectura, datasets, desarrollo, operaciones
└── notebooks/                        Exploración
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

Hay pruebas unitarias del pipeline de ingesta y de la política de seguridad de
las plantillas Bicep (`tests/unit/ingestion`, `tests/unit/infra`); no usan red,
Azure ni disco. El extra `dev` incluye las dependencias que necesitan.

## Colaboración

- Trabaja en ramas cortas a partir de `main` y abre un Pull Request en Azure
  DevOps.
- **No subas datasets, imágenes de documentos, checkpoints, pesos de modelos ni
  secretos.**
- Lee [CONTRIBUTING.md](CONTRIBUTING.md) para las convenciones de ramas,
  commits y revisión.

Licencia: pendiente de definir.
