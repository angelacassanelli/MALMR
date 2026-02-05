from enum import Enum
from langchain_ollama import ChatOllama
import json
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline


class Backend(str, Enum):
    """
    Enum representing supported model backends.

    Attributes:
        OLLAMA: Ollama LLM backend.
        HF: Generic HuggingFace backend (for local or remote).
        HF_LOCAL: HuggingFace local pipeline backend.
        HF_REMOTE: HuggingFace remote endpoint backend.
    """
    OLLAMA = "ollama"
    HF = "huggingface"
    HF_LOCAL = "huggingface_local"
    HF_REMOTE = "huggingface_remote"


def load_ollama(model, num_ctx, num_predict, temperature):
    """
    Load a ChatOllama model.

    Args:
        model (str): Ollama model ID (e.g., "qwen3:8b").
        num_ctx (int): Max context length in tokens.
        num_predict (int): Max tokens to generate.
        temperature (float): Sampling temperature.

    Returns:
        ChatOllama: Loaded Ollama chat model.
    """
    return ChatOllama(
        model=model,
        temperature=temperature,
        num_ctx=num_ctx,
        num_predict=num_predict
    )


def load_hf_remote(model, task, max_new_tokens, temperature):
    """
    Load a HuggingFace remote chat model.

    Args:
        model (str): HuggingFace repo ID (e.g., "Qwen/Qwen3-14B").
        task (str): Task type (e.g., "text-generation").
        max_new_tokens (int): Max tokens to generate.
        temperature (float): Sampling temperature.

    Returns:
        ChatHuggingFace: Loaded remote HuggingFace chat model.
    """
    return ChatHuggingFace(
        llm=HuggingFaceEndpoint(
            repo_id=model,
            task=task,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            timeout=600
        )
    )


def load_hf_local(model, task, max_new_tokens, temperature):
    """
    Load a HuggingFace local chat model via pipeline.

    Args:
        model (str): Local model ID.
        task (str): Task type (e.g., "text-generation").
        max_new_tokens (int): Max tokens to generate.
        temperature (float): Sampling temperature.

    Returns:
        ChatHuggingFace: Loaded local HuggingFace chat model.
    """
    return ChatHuggingFace(
        llm=HuggingFacePipeline.from_model_id(
            model_id=model,
            task=task,
            pipeline_kwargs={
                "max_new_tokens": max_new_tokens,
                "temperature": temperature
            }
        )
    )


def _patch_hf_tool_call_parser() -> None:
    """Patch HF tool-call parser to handle double-encoded JSON args."""
    try:
        import langchain_huggingface.chat_models.huggingface as hf_chat
    except Exception:
        return

    original = getattr(hf_chat, "parse_tool_call", None)
    if not callable(original):
        return

    def _parse_tool_call_with_double_json(raw_tool_call, *, partial=False, strict=False, return_id=True):
        parsed = original(
            raw_tool_call, partial=partial, strict=strict, return_id=return_id
        )
        if parsed and isinstance(parsed.get("args"), str):
            try:
                parsed_args = json.loads(parsed["args"])
                parsed["args"] = parsed_args
                tool_name = parsed.get("name", "unknown_tool")
                print(f"⚠️ Patched tool args from string to dict for {tool_name}")
            except json.JSONDecodeError:
                pass
        return parsed

    hf_chat.parse_tool_call = _parse_tool_call_with_double_json


def load_models(config):
    """
    Load LLM and SLM chat models based on the configuration.

    Supports backends:
      - Ollama
      - HuggingFace local
      - HuggingFace remote

    Args:
        CONFIG (dict): Configuration dictionary with model settings.
            Example structure:
            {
                "models": {
                    "backend": "ollama",
                    "temperature": 0,
                    "ollama": {
                        "llm": {"model": "qwen3:8b", "num_ctx": 40960, "num_predict": 4096},
                        "slm": {"model": "qwen3:4b", "num_ctx": 262144, "num_predict": 40960}
                    },
                    "huggingface": {
                        "llm": {"model": "Qwen/Qwen3-14B", "task": "text-generation", "max_new_tokens": 4096},
                        "slm": {"model": "Qwen/Qwen3-8B", "task": "text-generation", "max_new_tokens": 4096}
                    }
                }
            }

    Returns:
        Tuple[BaseChatModel, BaseChatModel]: The loaded LLM and SLM models.
    """

    MODELS = config.get("models")

    if not MODELS:
        raise ValueError("❌ Missing models configurations")

    backend = MODELS.get("backend")

    if not backend:
        raise ValueError("❌ Missing models' backend configuration")

    temperature = MODELS.get("temperature", 0)
    
    models_to_load = ["llm", "slm"]
    loaded_models = []

    if backend == Backend.OLLAMA:
        cfg = MODELS.get(Backend.OLLAMA)

        for model in models_to_load:
            m_cfg = cfg[model]
            if not m_cfg:
                raise ValueError(f"❌ Missing configuration for model '{model}' in backend '{backend}'")

            model_name = m_cfg["model"]
            num_ctx = m_cfg["num_ctx"]
            num_predict = m_cfg["num_predict"]

            if not all([model_name, num_ctx, num_predict]):
                raise ValueError(f"❌ Missing keys for '{model}' in backend '{backend}'")
            
            print(f"🔍 Loading model: {model_name}")
            
            loaded_models.append(load_ollama(model_name, num_ctx, num_predict, temperature))
        llm, slm = loaded_models

    elif backend in {Backend.HF_LOCAL, Backend.HF_REMOTE}:
        _patch_hf_tool_call_parser()
        cfg = MODELS.get(Backend.HF)
        
        for model in models_to_load:
            m_cfg = cfg[model] 
            if not m_cfg:
                raise ValueError(f"❌ Missing configuration for model '{model}' in backend '{backend}'")

            model_name = m_cfg["model"]
            max_new_tokens = m_cfg["max_new_tokens"]
            task = m_cfg["task"]            
            
            if not all([model_name, max_new_tokens, task]):
                raise ValueError(f"❌ Missing keys for '{model}' in backend '{backend}'")
            
            print(f"🔍 Loading model: {model_name}")

            if backend == Backend.HF_REMOTE:
                loaded_models.append(load_hf_remote(model_name, task, max_new_tokens, temperature))
            elif backend == Backend.HF_LOCAL:
                loaded_models.append(load_hf_local(model_name, task, max_new_tokens, temperature))

        llm, slm = loaded_models

    else:
        raise ValueError(f"❌ Unknown model backend: {backend}")
        
    print(f"✅ Models loaded using {backend} backend")
    return llm, slm

