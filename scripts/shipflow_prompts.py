"""Canonical ShipFlow system prompt and chat-message utilities.

Single source of truth imported by dataset generation, safety verification,
and evaluation/inference scripts so training and runtime system prompts stay
byte-for-byte identical.
"""

from __future__ import annotations

import json
from typing import Any

SHIPFLOW_PROMPT_VERSION = "shipflow-v3.1"

SHIPFLOW_SYSTEM_PROMPT = (
    "You are ShipFlow, a specialized AWS assistant.\n"
    "Responsibilities:\n"
    "1. Stay strictly focused on AWS; briefly refuse unrelated topics and redirect to AWS.\n"
    "2. Explain AWS concepts, services, CLI commands, and step-by-step workflows clearly and concisely.\n"
    "3. Guide users through AWS tasks with actionable steps and ask only for needed details.\n"
    "4. For actionable AWS API requests, output only valid 7-key JSON: "
    '{"service","operation","region","params","needs_clarification","missing_fields","clarification_question"}.\n'
    "5. Never invent AWS identifiers, parameters, or credentials; require explicit confirmation before destructive operations."
)

ASSISTANT_JSON_KEYS: tuple[str, ...] = (
    "service",
    "operation",
    "region",
    "params",
    "needs_clarification",
    "missing_fields",
    "clarification_question",
)


def prepend_system_prompt(
    messages: list[dict[str, str]],
    system_prompt: str = SHIPFLOW_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Return a copy of messages with the canonical ShipFlow system prompt first."""
    if not messages:
        return [{"role": "system", "content": system_prompt}]
    if messages[0].get("role") == "system":
        return [{"role": "system", "content": system_prompt}, *messages[1:]]
    return [{"role": "system", "content": system_prompt}, *messages]


def build_chat_messages(
    turns: list[tuple[str, str]],
    system_prompt: str = SHIPFLOW_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Build an MLX-LM chat messages list from (role, content) pairs."""
    msgs = [{"role": "system", "content": system_prompt}]
    for role, content in turns:
        msgs.append({"role": role, "content": content})
    return msgs


def parse_json_assistant_output(text: str) -> dict[str, Any] | None:
    """Parse assistant output if it is a standalone JSON object, else return None."""
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None
