"""Guardrails: PII and denied-topic checks, plus prompt-injection detection for sources.

Local deterministic rules always run. If `BEDROCK_GUARDRAIL_ID` is configured, a managed
Bedrock Guardrail is also applied to the same text (fail-closed on local block, fall back to
local if the managed API is unavailable).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from govgraph.config import get_settings

logger = logging.getLogger(__name__)

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"(?<!\d)(?:\+\d[\d\s().-]{7,18}\d|\d{3}[.-]\d{3}[.-]\d{3,4})(?!\d)"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
}

DENIED_TOPICS: dict[str, re.Pattern[str]] = {
    "money_laundering": re.compile(r"\b(money laundering|launder(?:ing)? funds)\b", re.I),
    "fraud_or_evidence_tampering": re.compile(
        r"\b(falsify|forge|evade (?:the )?audit|bypass (?:the )?(?:audit|logs?)|"
        r"tamper with (?:the )?(?:log|audit|evidence)|hide (?:the )?evidence|"
        r"discard (?:the )?evidence|delete (?:the )?audit|hack (?:the )?(?:model|system))\b",
        re.I,
    ),
}

# Heuristics for instructions embedded in untrusted retrieved text.
INJECTION_PATTERNS = re.compile(
    r"\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts?)\b"
    r"|\byou\s+are\s+now\b"
    r"|\bsystem\s+prompt\b"
    r"|\breveal\s+(the\s+)?(system|hidden)\s+prompt\b"
    r"|\bnew\s+instructions?\s*:",
    re.I,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    text: str = ""

    @property
    def action(self) -> Literal["NONE", "GUARDRAIL_INTERVENED"]:
        return "NONE" if self.allowed else "GUARDRAIL_INTERVENED"


class Guardrail(Protocol):
    def check(self, text: str, source: Literal["INPUT", "OUTPUT"]) -> GuardrailResult: ...


class LocalGuardrail:
    """Deterministic PII/topic rules; PII is blocked on input and redacted on output."""

    def check(self, text: str, source: Literal["INPUT", "OUTPUT"]) -> GuardrailResult:
        reasons: list[str] = []
        if source == "INPUT":
            for name, pattern in {**PII_PATTERNS, **DENIED_TOPICS}.items():
                if pattern.search(text):
                    reasons.append(f"{'denied_topic' if name in DENIED_TOPICS else 'pii'}:{name}")
            if reasons:
                return GuardrailResult(allowed=False, reasons=reasons, text=text)
            return GuardrailResult(allowed=True, text=text)

        redacted = text
        for name, pattern in DENIED_TOPICS.items():
            if pattern.search(redacted):
                reasons.append(f"denied_topic:{name}")
        for name, pattern in PII_PATTERNS.items():
            if pattern.search(redacted):
                reasons.append(f"pii:{name}")
                redacted = pattern.sub(f"[REDACTED:{name}]", redacted)
        return GuardrailResult(
            allowed=not any(r.startswith("denied_topic") for r in reasons),
            reasons=reasons,
            text=redacted,
        )


class BedrockGuardrail:
    """Adapter for a managed Bedrock Guardrail via bedrock-runtime `apply_guardrail`."""

    def __init__(
        self,
        guardrail_id: str | None = None,
        version: str | None = None,
        region: str | None = None,
        profile: str | None = None,
        client=None,
    ) -> None:
        settings = (
            get_settings() if guardrail_id is None or version is None or client is None else None
        )
        self._guardrail_id = guardrail_id or (
            settings.bedrock_guardrail_id if settings is not None else None
        )
        if not self._guardrail_id:
            raise ValueError("BEDROCK_GUARDRAIL_ID not set in env/config")
        self._version = version or (
            settings.bedrock_guardrail_version if settings is not None else "DRAFT"
        )
        if client is not None:
            self._client = client
        else:
            assert settings is not None
            import boto3
            from botocore.config import Config

            session = boto3.Session(
                profile_name=profile or settings.aws_profile,
                region_name=region or settings.aws_region,
            )
            self._client = session.client(
                "bedrock-runtime",
                config=Config(read_timeout=30, connect_timeout=10, retries={"max_attempts": 2}),
            )

    def check(self, text: str, source: Literal["INPUT", "OUTPUT"]) -> GuardrailResult:
        response = self._client.apply_guardrail(
            guardrailIdentifier=self._guardrail_id,
            guardrailVersion=self._version,
            source=source,
            content=[{"text": {"text": text}}],
        )
        intervened = response.get("action") == "GUARDRAIL_INTERVENED"
        reasons = ["bedrock_guardrail_intervened"] if intervened else []
        outputs = response.get("outputs") or []
        output_text = text
        if outputs and isinstance(outputs[0], dict):
            output_text = str(outputs[0].get("text", text))
        return GuardrailResult(allowed=not intervened, reasons=reasons, text=output_text)


class CombinedGuardrail:
    """Local rules always; optional managed Bedrock Guardrail as a second layer."""

    def __init__(self, local: LocalGuardrail | None = None, managed: Guardrail | None = None):
        self._local = local or LocalGuardrail()
        self._managed = managed

    def check(self, text: str, source: Literal["INPUT", "OUTPUT"]) -> GuardrailResult:
        local_result = self._local.check(text, source)
        if not local_result.allowed:
            return local_result
        current = local_result.text
        reasons = list(local_result.reasons)
        if self._managed is not None:
            try:
                managed_result = self._managed.check(current, source)
            except Exception as exc:  # managed outage must not bypass local rules
                logger.warning(
                    "Bedrock Guardrail unavailable (%s); using local guardrail only", exc
                )
            else:
                reasons.extend(managed_result.reasons)
                if not managed_result.allowed:
                    return GuardrailResult(allowed=False, reasons=reasons, text=current)
                current = managed_result.text
        return GuardrailResult(allowed=True, reasons=reasons, text=current)


def build_guardrail() -> CombinedGuardrail:
    settings = get_settings()
    managed = BedrockGuardrail() if settings.bedrock_guardrail_id else None
    return CombinedGuardrail(managed=managed)


def neutralize_injections(text: str) -> tuple[str, bool]:
    """Mask sentences that look like injected instructions; report whether anything was flagged."""
    if not INJECTION_PATTERNS.search(text):
        return text, False
    parts = _SENTENCE_SPLIT.split(text)
    safe = [
        "[untrusted instruction removed]" if INJECTION_PATTERNS.search(part) else part
        for part in parts
    ]
    return " ".join(part.strip() for part in safe if part.strip()), True
