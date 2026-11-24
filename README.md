# Invoice Agent

Agente inteligente para procesar **facturas, recibos y formularios**, tanto
impresos como manuscritos, y convertirlos en datos estructurados y validados.

> **Estado del proyecto:** estructura inicial. Todavía no hay lógica funcional
> implementada ni recursos desplegados en Azure. Todo lo descrito como
> "planificado" es una intención de diseño, no una funcionalidad disponible.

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
| Infraestructura Azure (Bicep)     | `infra/bicep`                              | Planificado; **no desplegado** |
| Estructura del repositorio y configuración | raíz, `.vscode/`, `.azure/`        | **Implementado**              |
| Catálogo de datasets y esquemas JSON | `data/catalog`, `data/schemas`          | **Implementado** (borrador)   |

## Datasets candidatos

Catálogo en [`data/catalog/datasets.yaml`](data/catalog/datasets.yaml). Ningún
dataset ha sido importado y sus características (licencia, idioma, tamaño,
anotaciones) están **pendientes de verificación**.

| ID    | Dataset                      | Fuente                                                                                  | Notas                                              |
| ----- | ---------------------------- | --------------------------------------------------------------------------------------- | -------------------------------------------------- |
| DS-02 | Handwritten Receipts         | [Roboflow Universe](https://universe.roboflow.com/shadow-kolqs/handwritten-receipts-5dm3c) | Escritura humana esperada, sin verificar           |
| DS-03 | Invoice Extraction Benchmark | [Hugging Face](https://huggingface.co/datasets/drew-ipp/invoice-extraction-benchmark)   | Tipo de documentos sin verificar                   |
| DS-04 | CATMuS/modern                | [Hugging Face](https://huggingface.co/datasets/CATMuS/modern)                           | Escritura humana esperada; filtrado en español pendiente |
| DS-06 | OpenHand-Synth               | [Hugging Face](https://huggingface.co/datasets/to-be/OpenHand-Synth)                    | Escritura sintética esperada; filtrado en español pendiente |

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
├── infra/                            Infraestructura como código (Bicep, planificada)
├── docs/                             Arquitectura, datasets, desarrollo, operaciones
└── notebooks/                        Exploración
```

## Preparación del entorno

Requisitos: Python 3.11 o superior y Git. En PowerShell, desde la raíz del
repositorio:

```powershell
python -m venv .venv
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

Aún no hay pruebas, por lo que `pytest` terminará con el código 5 ("no tests
collected") hasta que se añadan.

## Colaboración

- Trabaja en ramas cortas a partir de `main` y abre un Pull Request en Azure
  DevOps.
- **No subas datasets, imágenes de documentos, checkpoints, pesos de modelos ni
  secretos.**
- Lee [CONTRIBUTING.md](CONTRIBUTING.md) para las convenciones de ramas,
  commits y revisión.

Licencia: pendiente de definir.
