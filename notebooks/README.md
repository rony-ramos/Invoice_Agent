# notebooks

Notebooks reproducibles del proyecto. Se ejecutan en **Google Colab** (GPU T4 para entrenamiento/evaluación HTR y CPU para generación de shards) y se versionan **sin salidas** (`outputs: []`, `execution_count: null`) ni metadatos de sesión. El código reutilizable vive en `src/invoice_agent/`.

## Serie 1 — Base `CATMuS-es` y `TrOCR-E01`

| Notebook | Etapa | Qué hace | Deja (fuera de Git) |
| --- | --- | --- | --- |
| [`01_catmus_es_datos_baseline.ipynb`](01_catmus_es_datos_baseline.ipynb) | N1A/N1B | Descarga verificada de los 2 shards `L<spa>` de `CATMuS/modern` (DS-04), filtrado, partición reproducible y baseline `E00` en `test` | `catmus_es_v1.json`, `e00_test.jsonl` |
| [`02_trocr_e01_finetune.ipynb`](02_trocr_e01_finetune.ipynb) | N2A | Fine-tuning `E01` con `Seq2SeqTrainer`, comparación pareada `E00` vs. `E01`, análisis de diacríticos y publicación de `E01` en HF Hub | Checkpoint `E01`, curvas |
| [`03_agente_eval.ipynb`](03_agente_eval.ipynb) | N3B/N4A | Ablación por línea en 6 modos (OCR, `E00`, `E01`, política umbral, agente LLM, oráculo) y evaluación documental en `DS-03` | `n3b_summary.json`, CSV, PNG |
| [`04_demo_gradio.ipynb`](04_demo_gradio.ipynb) | N3B/N5A | Demo interactiva en Colab (`share=False`): extracción de factura/documento y comparativa `E00` vs. `E01` | — |

## Serie 2 — Dataset Sintético `Diffusion v1` y `TrOCR-E02`

| Notebook | Etapa | Qué hace | Deja (fuera de Git / HF) |
| --- | --- | --- | --- |
| [`06_diffusionpen_pilot.ipynb`](06_diffusionpen_pilot.ipynb) | Piloto | Evalúa DiffusionPen sobre IAM-OnDB para facturas en español y detecta la falla en generación directa de dígitos/fechas | Diagnóstico piloto |
| [`07_bank_build.ipynb`](07_bank_build.ipynb) | Banco v1 | Construye y audita el banco curado de piezas manuscritas aisladas (`0–9`, prefijos `F`/`FV` y vocabulario español) con 40 escritores disjuntos | `bank_v1.tar` (`4,079` archivos, SHA-256) |
| [`08_shard_generate.ipynb`](08_shard_generate.ipynb) | Shards CPU | Compone facturas completas de `PE`, `CO`, `ES` y `MX` con degradaciones (`clean`, `scan`, `photo`, `fax`) por shard verificable | Shards `00–09` |
| [`09_consolidate.ipynb`](09_consolidate.ipynb) | Dataset v1 | Verifica SHA-256 de todos los shards y consolida las `5,000` facturas / `214,152` recortes hacia `prxhh/invoice-agent-diffusion-v1` | Manifiestos y `crops_index_v1.parquet` |
| [`10_trocr_e02_finetune.ipynb`](10_trocr_e02_finetune.ipynb) | `TrOCR-E02` | Fine-tuning continuado desde `E01` con `6,000` recortes sintéticos + `3,800` replay de `CATMuS-es` y evaluación en `test` + control de no-olvido | Checkpoint `E02` en HF Hub |
| [`11_eval_e02_full_invoices.ipynb`](11_eval_e02_full_invoices.ipynb) | Eval E2E | Compara el agente completo con `TrOCR-E01` vs. `TrOCR-E02` sobre `30` facturas completas de `shard-09` con IC 95 % pareado | Tablas y resumen E2E |

Los resultados detallados están en [`evaluation/README.md`](../evaluation/README.md) y en el [`README.md`](../README.md) principal.

## Requisitos y reglas de higiene

- **Secretos (Colab Secrets, nunca en celdas):** `HF_TOKEN`, `HF_HUB_REPO`, `FOUNDRY_ENDPOINT`, `FOUNDRY_API_KEY`, `FOUNDRY_DEPLOYMENT` (`gpt-5-mini`).
- **Revisiones fijadas:** siempre `trust_remote_code=False` y SHA de commit exacto para datasets y modelos.
- **Sin salidas ni PII:** limpia todas las salidas (`outputs: []`, `execution_count: null`) antes de confirmar cambios y no subas facturas reales con datos personales.
