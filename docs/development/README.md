# Desarrollo

Guía para preparar el entorno local. El equipo local es una estación de
desarrollo; el procesamiento pesado se hará en Azure (planificado).

## Requisitos

- Git y acceso al repositorio en Azure DevOps. Si la autenticación falla,
  resuélvela con Git Credential Manager; no compartas ni guardes PAT en el
  repositorio.
- **Python 3.12** (fijado en `.python-version` y en la imagen de ingesta;
  3.11 también es compatible). Evita 3.13 o superior hasta verificar la
  compatibilidad con PaddleOCR/PaddlePaddle, PyTorch y transformers (TrOCR)
  antes de fijar versiones. Con `py -0p` ves los intérpretes instalados.
- Visual Studio Code (recomendado) con las extensiones de
  [`.vscode/extensions.json`](../../.vscode/extensions.json).

## Entorno

```powershell
py -3.12 -m venv .venv    # si 3.12 no está instalado, usa 3.11; no uses 3.13+
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

- `.venv` y `.env` están excluidos de Git.
- Completa `.env` solo con tus valores locales. Preferir autenticación con
  Microsoft Entra ID sobre claves de acceso.

## Calidad

```powershell
ruff check .            # incluye reglas de seguridad (S, equivalentes a bandit)
pytest
pip-audit -r requirements/ingestion.lock.txt   # vulnerabilidades de la imagen de ingesta
az bicep lint --file infra/bicep/main.bicep
```

## Convenciones

- Ramas, commits y Pull Requests: ver [CONTRIBUTING.md](../../CONTRIBUTING.md).
- Dependencias: se añaden en `pyproject.toml` junto con el módulo que las
  usa, justificadas en el Pull Request. El extra `ingestion` agrupa las del
  pipeline de ingesta (Azure Storage/Identity, requests, PyYAML, Pillow); al
  cambiarlo, regenera `requirements/ingestion.lock.txt` con hashes
  (`pip-compile --extra ingestion --generate-hashes --strip-extras -o requirements/ingestion.lock.txt pyproject.toml`).
  No se agregan otros SDKs de Azure hasta que se seleccionen los servicios.
- Un subpaquete de `src/invoice_agent/` se crea (con su `__init__.py`) cuando
  se implementa; mientras tanto, la carpeta solo tiene `.gitkeep`.
