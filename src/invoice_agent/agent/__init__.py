"""Subpaquete del agente inteligente: motores OCR/HTR, politicas, herramientas y validacion."""

from __future__ import annotations

from invoice_agent.agent.agent import InvoiceAgent
from invoice_agent.agent.crosscheck import cross_check_invoice
from invoice_agent.agent.engines import (
    EasyOCREngine,
    OCREngine,
    PaddleEngine,
    Recognition,
    TextRecognitionEngine,
    TextRegion,
    TrOCREngine,
    load_document_image,
)
from invoice_agent.agent.llm import (
    FoundryLLMClient,
    LLMClient,
    LLMResponse,
    ToolCall,
    sanitize_for_trace,
)
from invoice_agent.agent.policy import DEFAULT_CONFIDENCE_THRESHOLD, RoutingPolicy, route_line
from invoice_agent.agent.tools import TOOL_SPECS, AgentToolbox
from invoice_agent.agent.validate import ValidationResult, apply_validation, validate_invoice

__all__ = [
    "AgentToolbox",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "EasyOCREngine",
    "FoundryLLMClient",
    "InvoiceAgent",
    "LLMClient",
    "LLMResponse",
    "OCREngine",
    "PaddleEngine",
    "Recognition",
    "RoutingPolicy",
    "TOOL_SPECS",
    "TextRecognitionEngine",
    "TextRegion",
    "ToolCall",
    "TrOCREngine",
    "ValidationResult",
    "apply_validation",
    "cross_check_invoice",
    "load_document_image",
    "route_line",
    "sanitize_for_trace",
    "validate_invoice",
]
