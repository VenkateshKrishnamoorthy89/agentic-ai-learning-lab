from __future__ import annotations

import ast
from dataclasses import dataclass


MAX_CHARS_DEFAULT = 5000


@dataclass
class ValidationResult:
    ok: bool
    message: str = ""
    normalized_code: str = ""


def validate_python_code(code: str, max_chars: int = MAX_CHARS_DEFAULT) -> ValidationResult:
    if code is None or not code.strip():
        return ValidationResult(ok=False, message="Empty code snippet. Please paste Python code to review.")

    if len(code) > max_chars:
        return ValidationResult(
            ok=False,
            message=f"Code snippet too long ({len(code)} characters). Please keep it under {max_chars} characters."
        )

    try:
        ast.parse(code)
    except SyntaxError as e:
        loc = f"Line {e.lineno}, Col {e.offset}" if e.lineno else "Unknown location"
        return ValidationResult(ok=False, message=f"Invalid Python syntax detected ({loc}): {e.msg}")

    normalized = code.replace("\r\n", "\n").replace("\r", "\n")
    return ValidationResult(ok=True, normalized_code=normalized)
