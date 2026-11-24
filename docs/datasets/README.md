# Datasets

El catálogo oficial es [`data/catalog/datasets.yaml`](../../data/catalog/datasets.yaml).
Esta página explica cómo mantenerlo. **No se ha importado ningún dataset.**

## Datasets candidatos

| ID    | Nombre                       | Fuente             |
| ----- | ---------------------------- | ------------------ |
| DS-02 | Handwritten Receipts         | Roboflow Universe  |
| DS-03 | Invoice Extraction Benchmark | Hugging Face       |
| DS-04 | CATMuS/modern                | Hugging Face       |
| DS-06 | OpenHand-Synth               | Hugging Face       |

## Reglas del catálogo

- No inventar cantidades, idiomas, licencias, transcripciones ni anotaciones.
  Todo dato sin comprobar contra la fuente se marca `pending_verification`.
- Distinguir **escritura humana** de **sintética** (`writing_origin`). Los
  campos `*_expected` son expectativas inferidas del nombre, no hechos.
- El filtrado del español para CATMuS/modern y OpenHand-Synth está
  **pendiente**.
- Los datos no se suben a Git; se alojarán en Azure (planificado).

## Lista de verificación por dataset

Antes de marcar un dataset como verificado, completar en el catálogo:

1. Licencia y condiciones de uso (¿permite el uso previsto?).
2. Idiomas y distribución; necesidad de filtrar el español.
3. Origen de la escritura (humana, sintética o mixta).
4. Tamaño y particiones (train/validation/test).
5. Tipo de anotación y disponibilidad de transcripciones.
6. Formato y requisitos de acceso (autenticación, términos).

Cuando todos los campos estén comprobados, actualizar `verification.status` y
reflejar los cambios en los esquemas de [`data/schemas/`](../../data/schemas/)
si hace falta.
