# Arquitectura

**Estado: diseño previsto. Ningún componente de esta página está implementado
todavía y no hay recursos desplegados en Azure.**

## Principios

- **Azure** será la plataforma de datos, inferencia y procesamiento remoto.
- El **equipo local** es estación de desarrollo y administración.
- Datasets, imágenes, checkpoints, pesos y secretos **no se versionan**.
- Los motores (OCR, HTR, VLM) se acceden mediante **adaptadores**
  intercambiables, para poder compararlos y reemplazarlos.

## Flujo previsto

1. Se recibe un documento (imagen o PDF; impreso o manuscrito).
2. El **agente de decisión** analiza el documento y, mediante el **model
   router**, elige uno o varios motores.
3. Los **adaptadores** invocan OCR (PaddleOCR y otros), HTR (TrOCR) o VLM
   (Foundry y Roboflow).
4. La **normalización NLP** limpia y estandariza el texto y los campos.
5. La **validación** comprueba consistencia (p. ej. totales, fechas, formatos).
6. Se produce una salida estructurada según
   [`data/schemas/invoice.json`](../../data/schemas/invoice.json).
7. El módulo de **evaluación** mide CER/WER contra transcripciones de
   referencia.

## Mapa de componentes

| Componente         | Carpeta                           | Responsabilidad prevista                              |
| ------------------ | --------------------------------- | ----------------------------------------------------- |
| Agente             | `src/invoice_agent/agent`         | Decidir la estrategia de procesamiento                |
| Orquestación       | `src/invoice_agent/orchestration` | Coordinar el flujo de pasos                           |
| Model router       | `src/invoice_agent/model_router`  | Seleccionar el motor/modelo según el caso             |
| Adaptadores        | `src/invoice_agent/adapters`      | Interfaz uniforme hacia servicios y modelos           |
| OCR                | `src/invoice_agent/ocr`           | Texto impreso                                         |
| HTR                | `src/invoice_agent/htr`           | Texto manuscrito                                      |
| Extracción         | `src/invoice_agent/extraction`    | Extracción y normalización de campos                  |
| Validación         | `src/invoice_agent/validation`    | Reglas de consistencia                                |
| Almacenamiento     | `src/invoice_agent/storage`       | Acceso a datos y artefactos                           |

## Plataforma de datos en Azure

La plataforma de datos (Storage, Container Apps Job, ACR, Key Vault, Log
Analytics, red) y el pipeline de ingesta están **desplegados en `dev`**
(`rg-invoice-agent-dev`); el candado de borrado, el presupuesto y los secretos
siguen pendientes. Diseño, identidades, permisos, costos y supuestos:
[azure-data-platform.md](azure-data-platform.md).

## Decisiones pendientes

- Servicios de Azure para inferencia (Foundry, Azure ML) y sus SDKs; quedaron
  fuera de la plataforma de datos de esta fase.
- Criterios del agente para elegir entre OCR, HTR y VLM.
- Esquemas definitivos de salida (los actuales son borradores).
- Estrategia de fine-tuning y almacenamiento de checkpoints (fuera de Git).
- Alcance y viabilidad de Diffusion Models (línea experimental futura).
