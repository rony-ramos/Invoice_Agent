# Desarrollo

Guía para preparar el entorno local. El equipo local es una estación de
desarrollo; el procesamiento pesado se hará en Azure (planificado).

## Requisitos

- Git y acceso al repositorio en Azure DevOps. Si la autenticación falla,
  resuélvela con Git Credential Manager; no compartas ni guardes PAT en el
  repositorio.
- Python 3.11 o superior. La compatibilidad con PaddleOCR/PaddlePaddle,
  PyTorch y transformers (TrOCR) debe verificarse antes de fijar versiones.
- Visual Studio Code (recomendado) con las extensiones de
  [`.vscode/extensions.json`](../../.vscode/extensions.json).

## Entorno

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

- `.venv` y `.env` están excluidos de Git.
- Completa `.env` solo con tus valores locales. Preferir autenticación con
  Microsoft Entra ID sobre claves de acceso.

## Calidad

```powershell
ruff check .
pytest
```

## Convenciones

- Ramas, commits y Pull Requests: ver [CONTRIBUTING.md](../../CONTRIBUTING.md).
- Dependencias: se añaden en `pyproject.toml` junto con el módulo que las
  usa, justificadas en el Pull Request. No se agregan SDKs de Azure hasta que
  se seleccionen los servicios.
- Un subpaquete de `src/invoice_agent/` se crea (con su `__init__.py`) cuando
  se implementa; mientras tanto, la carpeta solo tiene `.gitkeep`.
