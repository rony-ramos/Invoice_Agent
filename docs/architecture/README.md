# Arquitectura

**Estado:** la plataforma de datos de Azure está desplegada en `dev`, y el agente ML-first está implementado
en `src/invoice_agent/agent/` y evaluado en Colab. Resultados: [`evaluation/README.md`](../../evaluation/README.md).

## Principios

- Datasets, imágenes, checkpoints, pesos y secretos **no se versionan**. En Git solo hay código, esquemas,
  el catálogo y la partición de índices `evaluation/splits/catmus_es_v1.json`.
- Toda fuente externa va fijada por revisión: SHA de commit en HF o versión en Roboflow, siempre con
  `trust_remote_code=False`.
- Los motores se inyectan detrás de protocolos (`OCREngine`, `LLMClient`), para poder compararlos,
  reemplazarlos y probarlos offline con dobles.
- El LLM nunca es el único punto de fallo: si no hay cliente, si falla o si agota los reintentos, el agente
  cae a un respaldo determinista que siempre marca `needs_review=True`.

## Vista general

```text
                  ┌──────────────── Google Colab (GPU T4) ────────────────┐
 HF Hub (público) │ notebooks 01-02: partición + fine-tuning E01           │──► HF Hub privado
 DS-03, DS-04 ───►│ notebooks 03-04: evaluación y demo Gradio (share=False)│    (checkpoint E01,
 revisión fijada  │        importa src/invoice_agent (zip o git clone)     │     revisión fijada)
                  └──────────────────────────┬─────────────────────────────┘
                                             │ texto OCR (nunca la imagen)
                                             ▼
                                Azure AI Foundry: deployment gpt-5-mini

 Plataforma de datos Azure (rg-invoice-agent-dev, desplegada):
   Container Apps Job de ingesta ──► Storage `raw` (bytes originales + manifiestos de procedencia)
   ACR · Key Vault · Log Analytics · VNet con Service Endpoint
```

La plataforma de Azure y el flujo ML van **en paralelo**. La ingesta guarda en `raw` una copia con
procedencia verificada de DS-03, DS-04 y DS-06. Los notebooks descargan los mismos archivos desde HF Hub
con la misma revisión fijada y los verifican por SHA-256: no leen del Storage, cuyo firewall solo admite la
subred del job.

## Agente (`src/invoice_agent/agent/`)

| Módulo | Responsabilidad |
| --- | --- |
| `engines.py` | `PaddleEngine` (RapidOCR ONNX, con EasyOCR como alternativa) para detección y OCR impreso; `TrOCREngine` para HTR por región (E00 base, E01 ajustado). Carga imágenes y PDF (página 1) con límite de píxeles |
| `policy.py` | `RoutingPolicy` (umbral 0.75) y `route_line`: releen con TrOCR las regiones vacías o con confianza menor que el umbral |
| `tools.py` | `AgentToolbox` con 3 herramientas para el LLM: `ocr_document`, `read_handwritten` y `validate_invoice` |
| `llm.py` | Protocolo `LLMClient` y `FoundryLLMClient` (endpoint v1 o clásico, `timeout` de 90 s, `reasoning_effort="low"` solo en modelos de razonamiento y redacción de secretos en trazas) |
| `agent.py` | `InvoiceAgent`: OCR obligatorio, bucle de tool-calling con tope de pasos y un reintento de validación, prompt con el esquema `invoice.json` explícito, limpieza de `null` y respaldo determinista con regex |
| `validate.py` | JSON Schema 2020-12 (`additionalProperties: false`), coherencia aritmética y de fechas, y `needs_review` si faltan `invoice_number`, `issue_date` o `total` |

`src/invoice_agent/evaluation/metrics.py` implementa CER/WER de corpus, el IC por bootstrap y la diferencia
pareada.

### Flujo de un documento

1. `ocr_document` detecta y reconoce las regiones.
2. Con LLM, el modelo decide qué regiones releer con `read_handwritten` (E01), arma el `invoice.json` y lo
   valida con `validate_invoice`, con un reintento si falla.
3. Sin LLM, o si este falla, la política relee las regiones dudosas y el respaldo extrae por regex
   `invoice_number`, `issue_date` y `total`.
4. `apply_validation` fija `extraction.needs_review`. La salida y la traza (sin bytes de imagen ni
   secretos) vuelven al llamador.

## Conclusión de diseño

**Política determinista en línea y LLM en documento completo.**

- A nivel de línea, la política de umbral elige lo mismo que el agente LLM (60/60) con 1/18 de la latencia.
- El LLM aporta en la estructuración del documento: tras M3 logra 90/85/95 % en número, fecha y total,
  frente a 35/45/10 % sin LLM, en una muestra pequeña de DS-03 sobre la que se diseñó M3.
- E01 solo está validado sobre un manuscrito del siglo XIX.

Detalle y salvedades en [`evaluation/README.md`](../../evaluation/README.md).

## Plataforma de datos en Azure

Storage, Container Apps Job, ACR, Key Vault, Log Analytics y red están **desplegados en `dev`**
(`rg-invoice-agent-dev`). Siguen pendientes el candado de borrado, el presupuesto y los secretos (por eso
DS-02 queda bloqueado). Diseño, identidades, permisos, costos y supuestos:
[azure-data-platform.md](azure-data-platform.md).

## Límites y pendientes

- **Fuera de la plataforma de datos:** el deployment de Foundry `gpt-5-mini`, el entrenamiento y la
  inferencia (Colab). No hay Azure ML ni un endpoint de inferencia propio.
- **Sin VLM ni Roboflow en el flujo:** DS-02 no se usa (sin transcripciones). Los subpaquetes previstos en
  el diseño inicial (`orchestration`, `model_router`, `adapters`, `ocr`, `htr`, `extraction`,
  `validation`, `storage`) no se crearon: su función quedó consolidada en `agent/`.
- **Pendiente en `src/`:** quitar el ejemplo `"DS-03"` del prompt, que el LLM copió en la demo.
- **Generalización:** no hay evidencia sobre recibos manuscritos modernos en español; falta un conjunto
  etiquetado independiente.
- **Línea experimental futura:** modelos de difusión.
