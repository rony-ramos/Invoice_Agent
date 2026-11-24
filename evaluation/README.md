# evaluation

Evaluación de calidad del reconocimiento y la extracción. **Estado: planificado;
todavía no hay código de evaluación ni resultados.**

## Métricas previstas

- **CER** (Character Error Rate): `(S + D + I) / N`, calculado a nivel de
  carácter, donde `S` son sustituciones, `D` eliminaciones, `I` inserciones y
  `N` el número de caracteres de la referencia.
- **WER** (Word Error Rate): la misma fórmula a nivel de palabra.
- Métricas de extracción de campos (exactitud por campo, totales, fechas):
  por definir junto con el esquema [`invoice.json`](../data/schemas/invoice.json).

## Protocolo previsto

- Comparar motores (OCR, HTR, VLM) sobre los mismos conjuntos de evaluación.
- Reportar por dataset y por tipo de escritura, **separando escritura humana
  y sintética**.
- Registrar versión del modelo, dataset y configuración de cada ejecución.

## Resultados

Las salidas generadas se escriben en `evaluation/outputs/` y
`evaluation/results/`, que están excluidas de Git. Los resultados y artefactos
se conservarán en Azure (planificado).
