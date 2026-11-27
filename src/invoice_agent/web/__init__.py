"""Aplicacion web (Gradio sobre FastAPI) para el agente de facturas.

Las importaciones son ligeras: Gradio, FastAPI y los motores ML se cargan solo al construir la
app (`create_asgi_app`) o al primer uso de cada pestana.
"""

from __future__ import annotations

from invoice_agent.web.app import create_asgi_app
from invoice_agent.web.config import WebAppConfig

__all__ = ["WebAppConfig", "create_asgi_app"]
