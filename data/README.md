# data

Metadatos, esquemas y documentación de datos. **Aquí no se versionan datos.**

| Carpeta       | Contenido                                                            | Versionado |
| ------------- | -------------------------------------------------------------------- | ---------- |
| `catalog/`    | [`datasets.yaml`](catalog/datasets.yaml): catálogo de datasets candidatos y su fuente (`source`) | Sí         |
| `schemas/`    | Esquemas JSON: `invoice.json`, `handwriting.json`, `layout.json` (borradores) y `manifest.json` (manifiesto de ingesta) | Sí         |
| `pipelines/`  | [Documentación del pipeline de ingesta](pipelines/README.md)         | Sí         |
| `raw/`, `interim/`, `processed/`, `external/`, `cache/` | Copias locales opcionales de datos | **No** (en `.gitignore`) |

## Reglas

- Los datasets, imágenes y transcripciones se almacenarán en Azure
  (planificado; todavía no hay recursos desplegados). El equipo local es una
  estación de desarrollo.
- Si necesitas una copia local para trabajar, colócala en las carpetas
  ignoradas (`raw/`, `interim/`, `processed/`, `external/`, `cache/`).
- Antes de usar un dataset hay que verificar sus campos marcados como
  `pending_verification` en el catálogo (licencia, idioma, anotaciones,
  tamaño). Ver [docs/datasets/README.md](../docs/datasets/README.md).
- Para ingerir un dataset hay que fijar su revisión/versión exacta en el
  catálogo mediante Pull Request (ver [pipelines/README.md](pipelines/README.md));
  mientras tanto solo se permite el modo `plan` (metadatos).
- Los esquemas de documentos son borradores y se revisarán cuando se verifiquen
  los datasets.
