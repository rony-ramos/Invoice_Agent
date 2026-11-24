# Guía de contribución

Gracias por colaborar en Invoice Agent. Este documento resume cómo trabajar en
el repositorio de forma ordenada y segura.

## Regla principal: qué NO se sube nunca al repositorio

Está prohibido hacer commit de:

- **Datasets** completos o parciales (imágenes, PDFs, transcripciones, CSV,
  Parquet, JSONL, ZIP, etc.). Los datos viven en Azure; en Git solo van el
  catálogo, los esquemas y la documentación.
- **Checkpoints y pesos de modelos** (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`,
  `*.safetensors`, etc.).
- **Secretos**: `.env`, claves de API, tokens (incluidos PAT de Azure DevOps y
  tokens de Hugging Face), cadenas de conexión, certificados y contraseñas.
- **Salidas generadas**: resultados de experimentos, logs y carpetas
  `outputs/`.

El [`.gitignore`](.gitignore) cubre estos casos, pero no sustituye tu revisión:
antes de cada commit ejecuta `git status` y revisa `git diff --staged`.

**Si subes un secreto por error**, considéralo comprometido: avisa al equipo,
revócalo o rótalo de inmediato y no confíes en borrarlo del último commit,
porque queda en el historial.

## Ramas

- `main` es la rama de integración. No se trabaja directamente sobre ella.
- Crea una rama corta desde `main` por cada cambio, con un prefijo y un nombre
  descriptivo en minúsculas separado por guiones:

| Prefijo     | Uso                                           |
| ----------- | --------------------------------------------- |
| `feat/`     | Nueva funcionalidad                           |
| `fix/`      | Corrección de errores                         |
| `chore/`    | Mantenimiento, estructura, configuración      |
| `docs/`     | Solo documentación                            |
| `refactor/` | Cambios internos sin alterar el comportamiento |
| `test/`     | Pruebas                                       |
| `exp/`      | Experimentos (fine-tuning, evaluaciones)      |

Ejemplo: `feat/trocr-adapter`.

## Commits

Usamos mensajes al estilo [Conventional Commits](https://www.conventionalcommits.org/):

```text
<tipo>(<ámbito opcional>): <descripción en imperativo, minúsculas>
```

Ejemplos:

```text
feat(htr): add TrOCR adapter
fix(validation): reject negative totals without credit-note flag
docs: describe dataset verification checklist
chore: initialize Invoice Agent project structure
```

- Un commit = un cambio coherente y pequeño.
- No mezcles cambios de formato masivos con cambios de lógica.
- No uses `--force` sobre ramas compartidas.

## Pull Requests

1. Publica tu rama y abre un Pull Request hacia `main` en Azure DevOps.
2. Describe **qué** cambia, **por qué** y **cómo se probó**.
3. Mantén el PR pequeño y enfocado en un solo objetivo.
4. Si añades una dependencia, justifícala en la descripción (qué módulo la
   usa y por qué es necesaria) y actualiza `pyproject.toml`.
5. Confirma en el PR que no incluye datasets, checkpoints, secretos ni salidas
   generadas.

## Revisión

- Todo PR necesita la revisión de al menos otra persona del equipo antes de
  integrarse.
- Quien revisa comprueba: corrección, claridad, pruebas, y que no se hayan
  colado datos, pesos o secretos.
- Resuelve los comentarios antes de integrar. La estrategia de integración
  (merge o squash) la define el equipo.
- Se recomienda configurar políticas de rama en Azure DevOps (revisión
  obligatoria, y checks de Ruff y Pytest cuando existan).

## Calidad de código

- Python 3.11 o superior y entorno virtual propio (`.venv`, ignorado por Git).
- Lint y formato con [Ruff](https://docs.astral.sh/ruff/): `ruff check .`
- Pruebas con Pytest: `pytest`
- Notebooks: limpia las salidas antes de hacer commit y no incluyas datos
  dentro de las celdas.

Consulta [docs/development/README.md](docs/development/README.md) para la
preparación del entorno.
