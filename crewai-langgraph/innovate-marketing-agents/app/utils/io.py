from __future__ import annotations

import json
import os
from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any, Dict, Tuple


def _jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    return obj


def save_output(
    *,
    engine: str,
    platform: str,
    content_md: str,
    trace: Dict[str, Any],
    out_dir: str = "outputs",
) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_platform = platform.lower().replace(" ", "_")
    md_path = os.path.join(out_dir, f"{ts}_{engine}_{safe_platform}.md")
    json_path = os.path.join(out_dir, f"{ts}_{engine}_{safe_platform}.json")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(content_md)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(trace), f, ensure_ascii=False, indent=2)

    return md_path, json_path
