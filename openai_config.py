# openai_config.py
# OpenAI configuration settings for AI analysis

import os
from typing import Dict, List, Optional, Tuple

CONF_DIR = "conf"
DEFAULT_MODEL = "gpt-4.1-mini"
DEFAULT_REASONING_EFFORT = "low"
MODEL_CONFIG_FILE = "openai_model.conf"
XAI_BASE_URL = "https://api.x.ai/v1"
# Rollback: set False to hide LM Studio. Change the address if the server uses another port.
LMSTUDIO_ENABLED = True
LMSTUDIO_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
LMSTUDIO_MODEL_ID = "lmstudio"
PROVIDER_KEYS_FILE = "ai_provider_keys.txt"
# Rollback: set False to ignore ai_provider_keys.txt and use the old key files only.
PROVIDER_KEYS_FILE_ENABLED = True
# Rollback: set False to hide Grok and keep the picker on OpenAI only.
GROK_MODELS_ENABLED = True
# Rollback: set False to restore the long technical-expert system prompt.
DIRECT_ANSWERS = True

# Rollback: set False to hide GPT-6 / Pro / GPT-5.6 tiers from the Model combobox.
# Persisted OPENAI_MODEL / conf/openai_model.conf values still work if set manually.
INCLUDE_LATEST_PREMIUM_MODELS = True

# Rollback: set False to hide the Effort slider from the toolbar.
SHOW_EFFORT_SLIDER = True

# Discrete effort steps for the toolbar slider (API reasoning.effort values).
# "none" is omitted: several GPT-6 flagship models reject it.
REASONING_EFFORT_LEVELS: List[str] = ["low", "medium", "high", "xhigh", "max"]
GROK_MAX_REASONING_EFFORT = "high"
REASONING_EFFORT_LABELS: Dict[str, str] = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "Extra",
    "max": "Max",
}

# (combobox label, API model id)
_GROK_MODELS: List[Tuple[str, str]] = [
    ("Grok 4.3", "grok-4.3"),
    ("Grok 4.7", "grok-4.7"),
]
_BASE_MODELS: List[Tuple[str, str]] = [
    ("GPT-4o", "gpt-4o"),
    ("GPT-4.1 Mini", "gpt-4.1-mini"),
    ("GPT-4.1", "gpt-4.1"),
    ("GPT-5 Nano", "gpt-5-nano"),
    ("GPT-5 Mini", "gpt-5-mini"),
    ("GPT-5", "gpt-5"),
    ("GPT-5.2", "gpt-5.2"),
    ("GPT-5.4 Nano", "gpt-5.4-nano"),
    ("GPT-5.4 Mini", "gpt-5.4-mini"),
    ("GPT-5.4", "gpt-5.4"),
    ("GPT-5.5", "gpt-5.5"),
]

# Latest available and premium OpenAI models (GPT-5.2/5.4/5.5 Pro, GPT-5.6, GPT-6)
_LATEST_PREMIUM_MODELS: List[Tuple[str, str]] = [
    ("GPT-5.2 Pro", "gpt-5.2-pro"),
    ("GPT-5.4 Pro", "gpt-5.4-pro"),
    ("GPT-5.5 Pro", "gpt-5.5-pro"),
    ("GPT-5.6 Luna", "gpt-5.6-luna"),
    ("GPT-5.6 Terra", "gpt-5.6-terra"),
    ("GPT-5.6 Sol", "gpt-5.6-sol"),
    ("GPT-6 Luna", "gpt-6-luna"),
    ("GPT-6 Sol", "gpt-6-sol"),
    ("GPT-6.1 Sol", "gpt-6.1-sol"),
    ("GPT-6 Astra", "gpt-6-astra"),
]


def _build_available_models() -> List[Tuple[str, str]]:
    """Merge base, premium, Grok, and LM Studio lists in stable UI order."""
    if INCLUDE_LATEST_PREMIUM_MODELS:
        # Insert Pro tiers next to their non-Pro siblings; append GPT-5.6 / GPT-6 at end.
        by_id = {model_id: (label, model_id) for label, model_id in _BASE_MODELS}
        for label, model_id in _LATEST_PREMIUM_MODELS:
            by_id[model_id] = (label, model_id)

        ordered_ids = [
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
            "gpt-5-nano",
            "gpt-5-mini",
            "gpt-5",
            "gpt-5.2",
            "gpt-5.2-pro",
            "gpt-5.4-nano",
            "gpt-5.4-mini",
            "gpt-5.4",
            "gpt-5.4-pro",
            "gpt-5.5",
            "gpt-5.5-pro",
            "gpt-5.6-luna",
            "gpt-5.6-terra",
            "gpt-5.6-sol",
            "gpt-6-luna",
            "gpt-6-sol",
            "gpt-6.1-sol",
            "gpt-6-astra",
        ]
        models = [by_id[model_id] for model_id in ordered_ids if model_id in by_id]
    else:
        models = list(_BASE_MODELS)

    if GROK_MODELS_ENABLED:
        models = models + list(_GROK_MODELS)
    if LMSTUDIO_ENABLED:
        models = models + [("LM Studio", LMSTUDIO_MODEL_ID)]
    return models


AVAILABLE_MODELS: List[Tuple[str, str]] = _build_available_models()

MODEL_ID_BY_LABEL = {label: model_id for label, model_id in AVAILABLE_MODELS}
LABEL_BY_MODEL_ID = {model_id: label for label, model_id in AVAILABLE_MODELS}


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in ("1", "true", "yes", "on")


def _load_provider_keys() -> Dict[str, str]:
    """Read ai_provider_keys.txt. Blank lines and comments are ignored."""
    if not PROVIDER_KEYS_FILE_ENABLED:
        return {}
    path = os.path.join(os.path.dirname(__file__), PROVIDER_KEYS_FILE)
    if not os.path.exists(path):
        return {}
    found: Dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                name, value = (part.strip() for part in stripped.split("=", 1))
                if name and value:
                    found[name.lower()] = value
    except OSError as exc:
        print(f"Error reading {PROVIDER_KEYS_FILE}: {exc}")
    if "xai" in found and "grok" not in found:
        found["grok"] = found["xai"]
    return found


def is_grok_model(model: str) -> bool:
    """Grok is served by the xAI API, not the OpenAI key."""
    return (model or "").lower().startswith("grok-")


def is_lmstudio_model(model: str) -> bool:
    """LM Studio is the local server. The menu id is not the loaded model name."""
    return LMSTUDIO_ENABLED and (model or "").lower() == LMSTUDIO_MODEL_ID


def uses_chat_completions(model: str) -> bool:
    """Grok and LM Studio do not speak the OpenAI Responses API."""
    return is_grok_model(model) or is_lmstudio_model(model)


def provider_label(model: str) -> str:
    """Name shown while a request for this model is in flight."""
    if is_lmstudio_model(model):
        return "LM Studio"
    return "Grok" if is_grok_model(model) else "OpenAI"


def pick_loaded_lmstudio_model(models: list) -> Optional[str]:
    """Choose a loaded chat model from LM Studio /api/v0/models."""
    for item in models:
        if not isinstance(item, dict):
            continue
        if item.get("state") != "loaded":
            continue
        if item.get("type") == "embeddings":
            continue
        model_id = item.get("id")
        if model_id:
            return str(model_id)
    return None


def pick_listed_lmstudio_model(models: list) -> Optional[str]:
    """First id from the OpenAI-compatible /v1/models list."""
    for item in models:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if model_id:
            return str(model_id)
    return None


def is_reasoning_model(model: str) -> bool:
    """GPT-5+ and GPT-6 reasoning models do not support temperature."""
    normalized = model.lower()
    if normalized.startswith("gpt-6"):
        return True
    if not normalized.startswith("gpt-5"):
        return False
    return "chat" not in normalized


def supports_reasoning_effort(model: str) -> bool:
    """Models that accept reasoning_effort (OpenAI GPT-5/6 reasoning and Grok)."""
    return is_reasoning_model(model) or is_grok_model(model)


def effective_reasoning_effort(model: str, effort: str) -> str:
    """Return the effort level to send for a model (Grok is capped at high)."""
    normalized = normalize_reasoning_effort(effort)
    if is_grok_model(model):
        cap_idx = REASONING_EFFORT_LEVELS.index(GROK_MAX_REASONING_EFFORT)
        if REASONING_EFFORT_LEVELS.index(normalized) > cap_idx:
            return GROK_MAX_REASONING_EFFORT
    return normalized


def normalize_reasoning_effort(value: str) -> str:
    """Map a user/env/conf value onto a supported effort level."""
    normalized = (value or "").strip().lower()
    aliases = {
        "extra": "xhigh",
        "extra-high": "xhigh",
        "extrahigh": "xhigh",
        "x-high": "xhigh",
        "maximum": "max",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized in REASONING_EFFORT_LEVELS:
        return normalized
    return DEFAULT_REASONING_EFFORT


def reasoning_effort_index(effort: str) -> int:
    normalized = normalize_reasoning_effort(effort)
    try:
        return REASONING_EFFORT_LEVELS.index(normalized)
    except ValueError:
        return REASONING_EFFORT_LEVELS.index(DEFAULT_REASONING_EFFORT)


def reasoning_effort_label(effort: str) -> str:
    return REASONING_EFFORT_LABELS.get(
        normalize_reasoning_effort(effort),
        REASONING_EFFORT_LABELS[DEFAULT_REASONING_EFFORT],
    )


def _resolve_model_config_path() -> str:
    config_path = os.path.join(CONF_DIR, MODEL_CONFIG_FILE)
    if os.path.exists(config_path):
        return config_path
    example_path = f"{config_path}.example"
    if os.path.exists(example_path):
        return example_path
    return config_path


def load_persisted_openai_settings() -> Dict[str, str]:
    """Load model / effort keys from conf/openai_model.conf."""
    path = _resolve_model_config_path()
    settings: Dict[str, str] = {}
    if not os.path.exists(path):
        return settings

    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, value = (part.strip() for part in stripped.split("=", 1))
                key_lower = key.lower()
                if key_lower in ("model", "reasoning_effort") and value:
                    settings[key_lower] = value
    except OSError as exc:
        print(f"Error loading OpenAI settings from {path}: {exc}")

    return settings


def load_persisted_model() -> Optional[str]:
    """Load model id from conf/openai_model.conf."""
    return load_persisted_openai_settings().get("model")


def load_persisted_reasoning_effort() -> Optional[str]:
    """Load reasoning effort from conf/openai_model.conf."""
    value = load_persisted_openai_settings().get("reasoning_effort")
    if not value:
        return None
    return normalize_reasoning_effort(value)


def save_persisted_openai_settings(
    model_id: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> None:
    """Save model and/or effort to conf/openai_model.conf, preserving other keys."""
    os.makedirs(CONF_DIR, exist_ok=True)
    path = os.path.join(CONF_DIR, MODEL_CONFIG_FILE)
    current = load_persisted_openai_settings()
    if model_id:
        current["model"] = model_id
    if reasoning_effort:
        current["reasoning_effort"] = normalize_reasoning_effort(reasoning_effort)

    if "model" not in current:
        current["model"] = DEFAULT_MODEL
    if "reasoning_effort" not in current:
        current["reasoning_effort"] = DEFAULT_REASONING_EFFORT

    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(
                "# OpenAI model selection (overrides default; OPENAI_MODEL / "
                "OPENAI_REASONING_EFFORT env still win on startup)\n"
            )
            handle.write(f"model = {current['model']}\n")
            handle.write(f"reasoning_effort = {current['reasoning_effort']}\n")
    except OSError as exc:
        print(f"Error saving OpenAI settings to {path}: {exc}")


def save_persisted_model(model_id: str) -> None:
    """Save model id to conf/openai_model.conf."""
    save_persisted_openai_settings(model_id=model_id)


def save_persisted_reasoning_effort(effort: str) -> None:
    """Save reasoning effort to conf/openai_model.conf."""
    save_persisted_openai_settings(reasoning_effort=effort)


def resolve_startup_model() -> str:
    """OPENAI_MODEL env > persisted conf > default."""
    env_model = os.getenv("OPENAI_MODEL")
    if env_model:
        return env_model

    persisted = load_persisted_model()
    if persisted and persisted in LABEL_BY_MODEL_ID:
        return persisted

    return DEFAULT_MODEL


def resolve_startup_reasoning_effort() -> str:
    """OPENAI_REASONING_EFFORT env > persisted conf > default."""
    env_effort = os.getenv("OPENAI_REASONING_EFFORT")
    if env_effort:
        return normalize_reasoning_effort(env_effort)

    persisted = load_persisted_reasoning_effort()
    if persisted:
        return persisted

    return DEFAULT_REASONING_EFFORT


class OpenAIConfig:
    """Configuration for OpenAI API integration."""

    # Standard short-context rates per 1M tokens (see OpenAI pricing docs).
    MODEL_PRICING: Dict[str, Dict[str, float]] = {
        "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
        "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
        "gpt-4.1": {"input": 2.00, "output": 8.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-5-nano": {"input": 0.05, "output": 0.40},
        "gpt-5-mini": {"input": 0.25, "output": 2.00},
        "gpt-5": {"input": 1.25, "output": 10.00},
        "gpt-5.2": {"input": 1.75, "output": 14.00},
        "gpt-5.2-pro": {"input": 21.00, "output": 168.00},
        "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
        "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
        "gpt-5.4": {"input": 2.50, "output": 15.00},
        "gpt-5.4-pro": {"input": 30.00, "output": 180.00},
        "gpt-5.5": {"input": 5.00, "output": 30.00},
        "gpt-5.5-pro": {"input": 30.00, "output": 180.00},
        "gpt-5.6-luna": {"input": 0.20, "output": 1.20},
        "gpt-5.6-terra": {"input": 2.00, "output": 12.00},
        "gpt-5.6-sol": {"input": 4.00, "output": 20.00},
        "gpt-6-luna": {"input": 0.10, "output": 0.50},
        "gpt-6-sol": {"input": 2.00, "output": 10.00},
        "gpt-6.1-sol": {"input": 2.00, "output": 10.00},
        "gpt-6-astra": {"input": 10.00, "output": 50.00},
        "grok-4.3": {"input": 1.25, "output": 2.50},
        "grok-4.7": {"input": 2.00, "output": 6.00},
        "lmstudio": {"input": 0.0, "output": 0.0},
    }

    def __init__(self):
        self._provider_keys = _load_provider_keys()
        self.api_key = self._provider_key("openai", "OPENAI_API_KEY", "openai_key.txt")
        self.xai_api_key = self._provider_key("grok", "XAI_API_KEY", "xai_key.txt")
        self.lmstudio_api_key = self._provider_key("lmstudio", "LMSTUDIO_API_KEY", "lmstudio_key.txt")
        # Optional xAI management key (different from the API key) for balance reads.
        self.xai_management_key = self._provider_key(
            "xai_management", "XAI_MANAGEMENT_KEY", "xai_management_key.txt"
        )

        self.model = resolve_startup_model()
        self.max_tokens = int(os.getenv("OPENAI_MAX_TOKENS", "1000"))
        self.temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
        self.reasoning_effort = resolve_startup_reasoning_effort()
        self.text_verbosity = os.getenv("OPENAI_TEXT_VERBOSITY", "medium")

        self.use_responses_api = _env_bool("USE_RESPONSES_API", True)
        self.stream_responses = _env_bool("OPENAI_STREAM", True)

        self.max_requests_per_minute = int(os.getenv("OPENAI_MAX_REQUESTS_PER_MINUTE", "60"))
        self.max_tokens_per_minute = int(os.getenv("OPENAI_MAX_TOKENS_PER_MINUTE", "120000"))

        self.cache_responses = _env_bool("OPENAI_CACHE_RESPONSES", True)
        self.cache_expiration_hours = int(os.getenv("OPENAI_CACHE_HOURS", "24"))

        self.use_fallback_on_error = _env_bool("OPENAI_USE_FALLBACK_ON_ERROR", True)
        self.fallback_to_template = _env_bool("OPENAI_FALLBACK_TO_TEMPLATE", True)

        if DIRECT_ANSWERS:
            self.system_instructions = (
                "You are a direct assistant. Answer what was asked in plain language. "
                "Do not lecture, moralize, or add a speech they did not ask for. "
                "Do not refuse homework or study questions."
            )
        else:
            self.system_instructions = (
                "You are a technical expert providing detailed analysis and recommendations "
                "for software development, system administration, and troubleshooting."
            )
        self.direct_answers = DIRECT_ANSWERS

    def _provider_key(self, provider: str, env_name: str, legacy_file: str) -> Optional[str]:
        if PROVIDER_KEYS_FILE_ENABLED:
            value = self._provider_keys.get(provider)
            if value:
                return value
        return self._get_named_key(env_name, legacy_file)

    def _get_named_key(self, env_name: str, filename: str) -> Optional[str]:
        api_key = os.getenv(env_name)
        if api_key and api_key.strip():
            return api_key.strip()

        config_file = os.path.join(os.path.dirname(__file__), filename)
        if os.path.exists(config_file):
            try:
                with open(config_file, "r", encoding="utf-8") as handle:
                    value = handle.read().strip()
                    return value or None
            except OSError as exc:
                print(f"Error reading {filename}: {exc}")

        return None

    def is_configured(self) -> bool:
        return self.api_key is not None and len(self.api_key.strip()) > 0

    def xai_is_configured(self) -> bool:
        return self.xai_api_key is not None and len(self.xai_api_key.strip()) > 0

    def get_model(self) -> str:
        return self.model

    def set_model(self, model_id: str) -> None:
        self.model = model_id

    def get_model_label(self) -> str:
        return LABEL_BY_MODEL_ID.get(self.model, self.model)

    def get_reasoning_effort(self) -> str:
        return self.reasoning_effort

    def get_effective_reasoning_effort(self) -> str:
        return effective_reasoning_effort(self.model, self.reasoning_effort)

    def set_reasoning_effort(self, effort: str) -> None:
        self.reasoning_effort = normalize_reasoning_effort(effort)

    def get_reasoning_effort_label(self) -> str:
        return reasoning_effort_label(self.get_effective_reasoning_effort())

    def is_current_model_reasoning(self) -> bool:
        return is_reasoning_model(self.model)

    def current_model_supports_effort(self) -> bool:
        return supports_reasoning_effort(self.model)

    def get_model_pricing(self) -> dict:
        return self.MODEL_PRICING.get(
            self.model,
            self.MODEL_PRICING[DEFAULT_MODEL],
        )

    def get_model_info(self) -> dict:
        return {
            "model": self.model,
            "model_label": self.get_model_label(),
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "text_verbosity": self.text_verbosity,
            "configured": self.is_configured(),
            "use_responses_api": self.use_responses_api,
            "stream_responses": self.stream_responses,
            "is_reasoning_model": self.is_current_model_reasoning(),
        }


openai_config = OpenAIConfig()
