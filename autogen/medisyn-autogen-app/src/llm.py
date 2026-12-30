from __future__ import annotations
from dataclasses import dataclass

from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelFamily, ModelInfo

from .config import SETTINGS


class LLMConfigError(RuntimeError):
    pass


def _infer_family(model_name: str) -> str:
    m = (model_name or "").lower().strip()

    if "gemini-2.5-flash" in m:
        return ModelFamily.GEMINI_2_5_FLASH

    if "gemini-2.5-pro" in m:
        return ModelFamily.GEMINI_2_5_PRO

    if "gemini-2.0-flash" in m:
        return ModelFamily.GEMINI_2_0_FLASH

    if "gemini-1.5-flash" in m:
        return ModelFamily.GEMINI_1_5_FLASH

    return ModelFamily.UNKNOWN


@dataclass
class ModelClientFactory:
    def build(self) -> OpenAIChatCompletionClient:
        if not SETTINGS.gemini_api_key:
            raise LLMConfigError(
                "Missing GEMINI_API_KEY. Set it in .env file."
            )

        model_info: ModelInfo = {
            "vision": False,
            "function_calling": False,
            "json_output": False,
            "structured_output": False,
            "family": _infer_family(SETTINGS.gemini_model),
        }

        return OpenAIChatCompletionClient(
            model=SETTINGS.gemini_model,
            api_key=SETTINGS.gemini_api_key,
            base_url=SETTINGS.gemini_base_url,
            model_info=model_info,
        )