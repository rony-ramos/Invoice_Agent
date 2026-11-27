"""Punto de entrada: `python -m invoice_agent.web [selfcheck]`.

- `selfcheck`: valida configuracion, esquema e imports offline (sin red ni descarga de modelos)
  y sale con codigo 0 si todo esta bien.
- sin argumentos: arranca uvicorn en `0.0.0.0:${WEB_PORT}`.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import sys
from collections.abc import Sequence

# Antes de importar Gradio: sin telemetria saliente.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

USAGE = "uso: python -m invoice_agent.web [selfcheck]"
# Se importan de verdad (ligeros); los pesados solo se localizan sin importarlos.
_REQUIRED_IMPORTS = ("PIL", "jsonschema", "fastapi", "uvicorn", "gradio")
_OPTIONAL_MODULES = (
    "torch",
    "transformers",
    "huggingface_hub",
    "rapidocr_onnxruntime",
    "pypdfium2",
    "openai",
    "azure.identity",
    "azure.storage.blob",
)


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def selfcheck() -> int:
    """Comprobacion offline. Imprime un JSON sin secretos y devuelve el codigo de salida."""
    from invoice_agent.agent.validate import resolve_schema_path, validate_invoice
    from invoice_agent.web.config import ConfigError, WebAppConfig

    report: dict[str, object] = {"ok": False}
    try:
        config = WebAppConfig.from_env()
    except ConfigError as exc:
        report["error"] = f"configuracion invalida: {exc}"
        print(json.dumps(report, ensure_ascii=False))
        return 1
    report["config"] = repr(config)

    try:
        schema_path = resolve_schema_path()
        probe = validate_invoice({"document_id": "selfcheck"})
    except Exception as exc:
        report["error"] = f"esquema invoice.json no disponible: {type(exc).__name__}: {exc}"
        print(json.dumps(report, ensure_ascii=False))
        return 1
    if probe.schema_errors:
        report["error"] = "el esquema rechaza una factura minima"
        print(json.dumps(report, ensure_ascii=False))
        return 1
    report["schema"] = schema_path.name

    missing = []
    for name in _REQUIRED_IMPORTS:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    if missing:
        report["error"] = f"faltan dependencias: {', '.join(missing)}"
        print(json.dumps(report, ensure_ascii=False))
        return 1
    report["optional_modules"] = {name: _module_available(name) for name in _OPTIONAL_MODULES}

    # Construye la app completa (rutas + UI) sin cargar ningun modelo.
    from invoice_agent.web.app import WebApp, create_asgi_app

    webapp = WebApp(config)
    create_asgi_app(webapp=webapp)
    if any(webapp.registry.status().values()):
        report["error"] = "la construccion de la app cargo motores (deberia ser perezosa)"
        print(json.dumps(report, ensure_ascii=False))
        return 1

    report["ok"] = True
    report["llm_mode"] = config.llm_mode_label
    report["storage_mode"] = "azure" if config.storage_enabled else "local"
    print(json.dumps(report, ensure_ascii=False))
    return 0


def serve() -> int:
    import uvicorn

    from invoice_agent.web.app import create_asgi_app
    from invoice_agent.web.config import WebAppConfig

    config = WebAppConfig.from_env()
    logging.getLogger(__name__).info("arrancando %r", config)
    uvicorn.run(
        create_asgi_app(config),
        host="0.0.0.0",  # noqa: S104 (contenedor: el ingress de Container Apps enruta aqui)
        port=config.port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="info",
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(
        level=os.environ.get("INVOICE_AGENT_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args == ["selfcheck"]:
        return selfcheck()
    if args:
        print(USAGE, file=sys.stderr)
        return 2
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
