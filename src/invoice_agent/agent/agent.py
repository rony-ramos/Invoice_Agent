"""Orquestador principal `InvoiceAgent` con bucle tool-calling y fallback determinista."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping
from typing import Any

from invoice_agent.agent.engines import OCREngine, load_document_image
from invoice_agent.agent.llm import LLMClient, LLMResponse, ToolCall, sanitize_for_trace
from invoice_agent.agent.policy import RoutingPolicy
from invoice_agent.agent.tools import TOOL_SPECS, AgentToolbox
from invoice_agent.agent.validate import apply_validation

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)

_SYSTEM_PROMPT = (
    "Eres un agente extractor de facturas estructuradas. Ya dispones de las regiones "
    "detectadas por ocr_document. Decide si alguna region manuscrita o de baja confianza "
    "requiere relectura con read_handwritten, construye un JSON valido segun el esquema "
    "invoice.json (incluyendo document_id) y verificalo llamando a validate_invoice."
)


def _extract_json_dict(content: str | None) -> dict[str, Any] | None:
    if not content or not isinstance(content, str):
        return None
    stripped = content.strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        stripped = match.group(1).strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _assistant_message_from_response(response: LLMResponse) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": response.content}
    if response.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in response.tool_calls
        ]
    return msg


class InvoiceAgent:
    """Agente inteligente de extraccion de facturas con respaldo determinista."""

    def __init__(
        self,
        ocr_engine: OCREngine,
        htr_e01_engine: OCREngine,
        *,
        htr_base_engine: OCREngine | None = None,
        llm_client: LLMClient | None = None,
        policy: RoutingPolicy | None = None,
        max_steps: int = 6,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps debe ser >= 1")
        self.ocr_engine = ocr_engine
        self.htr_e01_engine = htr_e01_engine
        self.htr_base_engine = htr_base_engine
        self.llm_client = llm_client
        self.policy = policy or RoutingPolicy()
        self.max_steps = max_steps

    def _run_deterministic_fallback(
        self,
        *,
        toolbox: AgentToolbox,
        document_id: str,
        reason: str,
        step: int,
        trace: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        pending_ids = self.policy.select_region_ids(toolbox.current_regions)
        reread_results: list[dict[str, Any]] = []
        if pending_ids:
            try:
                htr_out = toolbox.read_handwritten(pending_ids, model="e01")
                reread_results = list(htr_out.get("results", []))
            except Exception as exc:
                trace.append(
                    sanitize_for_trace(
                        {
                            "step": step,
                            "action": "fallback_htr_error",
                            "error": str(exc),
                        }
                    )
                )

        regions = toolbox.current_regions
        avg_conf = sum(r.confidence for r in regions) / len(regions) if regions else 0.0
        avg_conf = max(0.0, min(1.0, float(avg_conf)))
        engine_names = sorted({r.engine for r in regions if r.engine}) or ["deterministic"]

        candidate: dict[str, Any] = {
            "document_id": document_id,
            "document_type": "invoice",
            "extraction": {
                "engine": f"{'+'.join(engine_names)}+policy",
                "confidence": round(avg_conf, 4),
                "needs_review": True,
            },
        }
        final_invoice, validation = apply_validation(candidate)
        final_invoice.setdefault("extraction", {})["needs_review"] = True

        trace.append(
            sanitize_for_trace(
                {
                    "step": step,
                    "action": "deterministic_fallback",
                    "reason": reason,
                    "reread_region_ids": pending_ids,
                    "reread_count": len(reread_results),
                    "needs_review": True,
                    "validation": validation.to_dict(),
                }
            )
        )
        return final_invoice, trace

    def run(
        self,
        image: Any,
        *,
        document_id: str | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Ejecuta el agente sobre `image` y devuelve `(invoice_json, trace)`."""
        doc_id = (document_id or "").strip() or f"doc-{uuid.uuid4().hex[:12]}"
        loaded_image = load_document_image(image)
        toolbox = AgentToolbox(
            loaded_image,
            self.ocr_engine,
            self.htr_e01_engine,
            htr_base_engine=self.htr_base_engine,
        )
        trace: list[dict[str, Any]] = []

        # Paso 1 obligatorio: OCR del documento completo.
        regions_payload = toolbox.ocr_document()
        trace.append(
            sanitize_for_trace(
                {
                    "step": 1,
                    "action": "ocr_document",
                    "region_count": len(regions_payload),
                    "regions": regions_payload,
                }
            )
        )

        if self.llm_client is None:
            return self._run_deterministic_fallback(
                toolbox=toolbox,
                document_id=doc_id,
                reason="llm_client_not_configured",
                step=2,
                trace=trace,
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "document_id": doc_id,
                        "regions": regions_payload,
                        "confidence_threshold": self.policy.confidence_threshold,
                    },
                    ensure_ascii=False,
                ),
            },
        ]

        validation_failures = 0
        fallback_reason = "max_steps_exceeded"
        next_step = 2

        for step in range(2, self.max_steps + 1):
            next_step = step + 1
            try:
                response = self.llm_client.chat(messages, tools=TOOL_SPECS)
            except Exception as exc:
                trace.append(
                    sanitize_for_trace(
                        {
                            "step": step,
                            "action": "llm_error",
                            "error": str(exc),
                        }
                    )
                )
                fallback_reason = "llm_error"
                break

            trace.append(
                sanitize_for_trace(
                    {
                        "step": step,
                        "action": "llm_turn",
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in response.tool_calls
                        ],
                        "has_content": bool(response.content),
                        "finish_reason": response.finish_reason,
                    }
                )
            )
            messages.append(_assistant_message_from_response(response))

            if response.tool_calls:
                abort_to_fallback = False
                for tc in response.tool_calls:
                    tool_result = toolbox.dispatch(tc.name, tc.arguments)
                    trace.append(
                        sanitize_for_trace(
                            {
                                "step": step,
                                "action": f"tool:{tc.name}",
                                "tool_call_id": tc.id,
                                "arguments": tc.arguments,
                                "result": tool_result,
                            }
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(tool_result, ensure_ascii=False),
                        }
                    )

                    if tc.name == "validate_invoice":
                        if tool_result.get("ok") and tool_result.get("valid"):
                            candidate = tc.arguments.get("invoice")
                            if isinstance(candidate, Mapping):
                                final_invoice, _ = apply_validation(dict(candidate))
                                return final_invoice, trace
                        validation_failures += 1
                        if validation_failures > 1:
                            fallback_reason = "validation_retry_exhausted"
                            abort_to_fallback = True
                            break

                if abort_to_fallback:
                    break
                continue

            parsed_invoice = _extract_json_dict(response.content)
            if parsed_invoice is not None:
                parsed_invoice.setdefault("document_id", doc_id)
                val_report = toolbox.validate_invoice(parsed_invoice)
                trace.append(
                    sanitize_for_trace(
                        {
                            "step": step,
                            "action": "validate_content",
                            "result": val_report,
                        }
                    )
                )
                if val_report.get("valid"):
                    final_invoice, _ = apply_validation(parsed_invoice)
                    return final_invoice, trace

                validation_failures += 1
                if validation_failures > 1:
                    fallback_reason = "validation_retry_exhausted"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "La factura fallo validate_invoice. Relee regiones dudosas con "
                            "read_handwritten si es necesario y corrige los errores en 1 "
                            "reintento: " + json.dumps(val_report, ensure_ascii=False)
                        ),
                    }
                )
            else:
                validation_failures += 1
                if validation_failures > 1:
                    fallback_reason = "invalid_llm_output"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Responde con llamadas a herramientas o un objeto JSON valido "
                            "conforme a invoice.json."
                        ),
                    }
                )

        return self._run_deterministic_fallback(
            toolbox=toolbox,
            document_id=doc_id,
            reason=fallback_reason,
            step=next_step,
            trace=trace,
        )


__all__ = ["InvoiceAgent", "ToolCall"]
