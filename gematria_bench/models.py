"""API models evaluated through OpenRouter, with the provider each run was pinned to."""

API_MODELS = {
    # OpenRouter slug: {"name": display name, "provider": pinned OpenRouter provider}
    "deepseek/deepseek-v4.1-flash-1214": {"name": "DeepSeek V4.1 Flash", "provider": "Inferact vLLM"},
    "qwen/qwen4-35b-a3b": {"name": "Qwen4 35B-A3B", "provider": "Darkbloom"},
    "thinkingmachines/inkling-2-mini": {"name": "Inkling 2 Mini", "provider": "NextBit"},
}

# Exact request parameters (besides "messages"); see scripts/run_api_models.py.
MAX_TOKENS = 4


def request_params(model):
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "usage": {"include": True},
        "reasoning": {"enabled": False},
        "logprobs": True,
        "top_logprobs": 20,
        "provider": {"order": [API_MODELS[model]["provider"]], "allow_fallbacks": False, "require_parameters": True},
    }


def slug(m):
    return m.replace("/", "__").replace(":", "_")
