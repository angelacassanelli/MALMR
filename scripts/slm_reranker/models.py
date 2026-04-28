from enum import Enum
import json
import re
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

try:
    from langchain_openai import ChatOpenAI
except Exception:
    ChatOpenAI = None


class Backend(str, Enum):
    """
    Enum representing supported model backends.

    Attributes:
        HF: HuggingFace config section key.
        HF_REMOTE: HuggingFace remote endpoint backend.
        HYBRID: HuggingFace remote orchestrator + local vLLM specialists.
        VLLM: OpenAI-compatible vLLM server backend.
    """
    HF = "huggingface"
    HF_REMOTE = "huggingface_remote"
    HYBRID = "hybrid"
    VLLM = "vllm"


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

def load_vllm(model, base_url, max_tokens, temperature, api_key="EMPTY", timeout_s=600):
    """
    Load a vLLM chat model via its OpenAI-compatible server.

    Args:
        model (str): Model name exposed by the vLLM server.
        base_url (str): Server base URL, with or without trailing /v1.
        max_tokens (int): Max tokens to generate.
        temperature (float): Sampling temperature.
        api_key (str): API key accepted by the server. vLLM commonly uses a dummy value.
        timeout_s (int | float): Request timeout in seconds.

    Returns:
        ChatOpenAI: Loaded chat model targeting the vLLM server.
    """
    if ChatOpenAI is None:
        raise ImportError(
            "❌ Missing optional dependency 'langchain-openai'. "
            "Install it to use the vllm backend."
        )

    normalized_base_url = str(base_url).rstrip("/")
    if not normalized_base_url.endswith("/v1"):
        normalized_base_url = f"{normalized_base_url}/v1"

    return ChatOpenAI(
        model=model,
        base_url=normalized_base_url,
        api_key=api_key or "EMPTY",
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout_s,
        max_retries=0,
    )


_TOOL_CALL_PATTERN = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    flags=re.DOTALL | re.IGNORECASE,
)
_FENCED_JSON_PATTERN = re.compile(
    r"```json\s*(.*?)\s*```",
    flags=re.DOTALL | re.IGNORECASE,
)


def _load_json_with_simple_balancing(text: str):
    """Best-effort JSON loader for slightly truncated textual tool calls."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        open_braces = text.count("{")
        close_braces = text.count("}")
        open_brackets = text.count("[")
        close_brackets = text.count("]")

        if close_braces < open_braces or close_brackets < open_brackets:
            balanced_text = (
                text
                + ("]" * max(open_brackets - close_brackets, 0))
                + ("}" * max(open_braces - close_braces, 0))
            )
            return json.loads(balanced_text)
        raise


def _normalize_nested_json_strings(value):
    """Recursively decode nested JSON-looking strings inside tool-call arguments."""
    if isinstance(value, str):
        stripped_value = value.strip()
        if not stripped_value or stripped_value[0] not in "[{":
            return value
        try:
            parsed_value = _load_json_with_simple_balancing(stripped_value)
        except json.JSONDecodeError:
            return value
        return _normalize_nested_json_strings(parsed_value)

    if isinstance(value, list):
        return [_normalize_nested_json_strings(item) for item in value]

    if isinstance(value, dict):
        return {
            key: _normalize_nested_json_strings(item)
            for key, item in value.items()
        }

    return value


def _normalize_tool_args(arguments):
    """Normalize tool-call arguments to a JSON-serializable object when possible."""
    if isinstance(arguments, str):
        try:
            arguments = _load_json_with_simple_balancing(arguments)
        except json.JSONDecodeError:
            return arguments
    return _normalize_nested_json_strings(arguments)


def _content_to_text(content) -> str:
    """Best-effort conversion of structured chat content blocks to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        for key in ("text", "content", "value"):
            value = content.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                nested_value = value.get("value")
                if isinstance(nested_value, str):
                    return nested_value
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, list):
        return "".join(_content_to_text(block) for block in content)
    return str(content)


def _to_raw_tool_call(payload: dict, *, index: int) -> dict | None:
    """Convert multiple common textual tool-call payload shapes to OpenAI raw_tool_calls."""
    if not isinstance(payload, dict):
        return None

    function_payload = payload.get("function")
    tool_name = (
        payload.get("name")
        or payload.get("tool_name")
        or (function_payload.get("name") if isinstance(function_payload, dict) else None)
    )
    if not tool_name:
        return None

    arguments = payload.get("arguments")
    if arguments is None:
        arguments = payload.get("args")
    if arguments is None:
        arguments = payload.get("parameters")
    if arguments is None and isinstance(function_payload, dict):
        arguments = function_payload.get("arguments")
    if arguments is None:
        arguments = {}

    normalized_arguments = _normalize_tool_args(arguments)
    return {
        "id": payload.get("id", f"textual-tool-call-{index}"),
        "index": payload.get("index", index),
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": json.dumps(normalized_arguments),
        },
    }


def _payload_to_raw_tool_calls(payload, *, start_index: int = 0) -> list[dict]:
    """Convert a dict/list payload into a list of OpenAI-style raw tool calls."""
    raw_tool_calls = []

    if isinstance(payload, dict):
        raw_tool_call = _to_raw_tool_call(payload, index=start_index)
        if raw_tool_call is not None:
            raw_tool_calls.append(raw_tool_call)
        return raw_tool_calls

    if isinstance(payload, list):
        for offset, item in enumerate(payload):
            if not isinstance(item, dict):
                return []
            raw_tool_call = _to_raw_tool_call(item, index=start_index + offset)
            if raw_tool_call is None:
                return []
            raw_tool_calls.append(raw_tool_call)

    return raw_tool_calls


def _extract_tool_calls_from_content(content: str) -> tuple[list[dict], str]:
    """
    Recover tool calls encoded as assistant text.

    Supported formats:
    - one or more <tool_call>{...}</tool_call> XML blocks
    - a fenced ```json``` block containing a tool-call dict or list
    - a raw JSON dict/list containing a tool-call payload
    """
    raw_tool_calls = []
    content = content or ""
    cleaned_content = content

    for match in _TOOL_CALL_PATTERN.finditer(content):
        candidate = match.group(1).strip()
        try:
            payload = _load_json_with_simple_balancing(candidate)
        except json.JSONDecodeError:
            continue

        raw_tool_calls.extend(
            _payload_to_raw_tool_calls(payload, start_index=len(raw_tool_calls))
        )

    if raw_tool_calls:
        cleaned_content = _TOOL_CALL_PATTERN.sub("", content).strip()
        return raw_tool_calls, cleaned_content

    candidates = []
    stripped = content.strip()
    if stripped:
        candidates.append(stripped)
    candidates.extend(block.strip() for block in _FENCED_JSON_PATTERN.findall(content))

    for candidate in candidates:
        try:
            payload = _load_json_with_simple_balancing(candidate)
        except json.JSONDecodeError:
            continue

        raw_tool_calls = _payload_to_raw_tool_calls(payload)
        if raw_tool_calls:
            return raw_tool_calls, ""

    return [], content


def _patch_openai_tool_call_parser() -> None:
    """Patch OpenAI-compatible chat models to recover textual tool calls."""
    if ChatOpenAI is None:
        return

    try:
        import langchain_openai.chat_models.base as openai_chat
    except Exception:
        return

    if getattr(openai_chat, "_slmreranker_textual_tool_patch_applied", False):
        return

    original_parse_tool_call = getattr(openai_chat, "parse_tool_call", None)
    original_convert_dict_to_message = getattr(openai_chat, "_convert_dict_to_message", None)
    original_convert_delta_to_message_chunk = getattr(openai_chat, "_convert_delta_to_message_chunk", None)

    if not callable(original_convert_dict_to_message):
        return

    if callable(original_parse_tool_call):
        def _parse_tool_call_with_double_json(raw_tool_call, *, partial=False, strict=False, return_id=True):
            parsed = original_parse_tool_call(
                raw_tool_call, partial=partial, strict=strict, return_id=return_id
            )
            if parsed and "args" in parsed:
                original_args = parsed.get("args")
                try:
                    parsed["args"] = _normalize_tool_args(original_args)
                    tool_name = parsed.get("name", "unknown_tool")
                    if parsed["args"] != original_args:
                        print(f"⚠️ [ORCHESTRATOR] TOOL_ARGS_PATCHED tool={tool_name}")
                except json.JSONDecodeError:
                    pass
            return parsed

        openai_chat.parse_tool_call = _parse_tool_call_with_double_json

    def _convert_dict_to_message_with_textual_tool_calls(_dict):
        if _dict.get("role") == "assistant" and not _dict.get("tool_calls"):
            content = _content_to_text(_dict.get("content", ""))
            raw_tool_calls, cleaned_content = _extract_tool_calls_from_content(content)
            if raw_tool_calls:
                patched_dict = dict(_dict)
                patched_dict["tool_calls"] = raw_tool_calls
                patched_dict["content"] = cleaned_content
                print(
                    f"⚠️ [ORCHESTRATOR] TEXTUAL_TOOL_CALLS_RECOVERED "
                    f"source=openai_assistant_content count={len(raw_tool_calls)}"
                )
                return original_convert_dict_to_message(patched_dict)
        return original_convert_dict_to_message(_dict)

    openai_chat._convert_dict_to_message = _convert_dict_to_message_with_textual_tool_calls

    if callable(original_convert_delta_to_message_chunk):
        def _convert_delta_to_message_chunk_with_textual_tool_calls(_dict, default_class):
            role = _dict.get("role")
            if role in (None, "assistant") and not _dict.get("tool_calls"):
                content = _content_to_text(_dict.get("content", ""))
                raw_tool_calls, cleaned_content = _extract_tool_calls_from_content(content)
                if raw_tool_calls:
                    patched_dict = dict(_dict)
                    patched_dict["tool_calls"] = raw_tool_calls
                    patched_dict["content"] = cleaned_content
                    print(
                        f"⚠️ [ORCHESTRATOR] TEXTUAL_TOOL_CALLS_RECOVERED "
                        f"source=openai_assistant_chunk count={len(raw_tool_calls)}"
                    )
                    return original_convert_delta_to_message_chunk(patched_dict, default_class)
            return original_convert_delta_to_message_chunk(_dict, default_class)

        openai_chat._convert_delta_to_message_chunk = _convert_delta_to_message_chunk_with_textual_tool_calls

    openai_chat._slmreranker_textual_tool_patch_applied = True


def _patch_hf_tool_call_parser() -> None:
    """Patch HF tool-call parsing for textual tool calls in both invoke and stream paths."""
    try:
        import langchain_huggingface.chat_models.huggingface as hf_chat
    except Exception:
        return

    if getattr(hf_chat, "_slmreranker_textual_tool_patch_applied", False):
        return

    original_parse_tool_call = getattr(hf_chat, "parse_tool_call", None)
    original_convert_dict_to_message = getattr(hf_chat, "_convert_dict_to_message", None)
    original_convert_chunk_to_message_chunk = getattr(hf_chat, "_convert_chunk_to_message_chunk", None)
    if (
        not callable(original_parse_tool_call)
        or not callable(original_convert_dict_to_message)
        or not callable(original_convert_chunk_to_message_chunk)
    ):
        return

    def _parse_tool_call_with_double_json(raw_tool_call, *, partial=False, strict=False, return_id=True):
        parsed = original_parse_tool_call(
            raw_tool_call, partial=partial, strict=strict, return_id=return_id
        )
        if parsed and "args" in parsed:
            original_args = parsed.get("args")
            try:
                parsed["args"] = _normalize_tool_args(original_args)
                tool_name = parsed.get("name", "unknown_tool")
                if parsed["args"] != original_args:
                    print(f"⚠️ [ORCHESTRATOR] TOOL_ARGS_PATCHED tool={tool_name}")
            except json.JSONDecodeError:
                pass
        return parsed

    def _convert_dict_to_message_with_textual_tool_calls(_dict):
        if _dict.get("role") == "assistant" and not _dict.get("tool_calls"):
            content = _content_to_text(_dict.get("content", ""))
            raw_tool_calls, cleaned_content = _extract_tool_calls_from_content(content)
            if raw_tool_calls:
                patched_dict = dict(_dict)
                patched_dict["tool_calls"] = raw_tool_calls
                patched_dict["content"] = cleaned_content
                print(f"⚠️ [ORCHESTRATOR] TEXTUAL_TOOL_CALLS_RECOVERED source=assistant_content count={len(raw_tool_calls)}")
                return original_convert_dict_to_message(patched_dict)
        return original_convert_dict_to_message(_dict)

    def _convert_chunk_to_message_chunk_with_textual_tool_calls(chunk, default_class):
        try:
            choice = chunk["choices"][0]
            delta = choice["delta"]
        except (KeyError, IndexError, TypeError):
            return original_convert_chunk_to_message_chunk(chunk, default_class)

        role = delta.get("role")
        if role in (None, "assistant") and not delta.get("tool_calls"):
            content = _content_to_text(delta.get("content", ""))
            raw_tool_calls, cleaned_content = _extract_tool_calls_from_content(content)
            if raw_tool_calls:
                patched_chunk = dict(chunk)
                patched_choices = list(chunk["choices"])
                patched_choice = dict(choice)
                patched_delta = dict(delta)
                patched_delta["tool_calls"] = raw_tool_calls
                patched_delta["content"] = cleaned_content
                patched_choice["delta"] = patched_delta
                patched_choices[0] = patched_choice
                patched_chunk["choices"] = patched_choices
                print(f"⚠️ [ORCHESTRATOR] TEXTUAL_TOOL_CALLS_RECOVERED source=assistant_stream_chunk count={len(raw_tool_calls)}")
                return original_convert_chunk_to_message_chunk(patched_chunk, default_class)

        return original_convert_chunk_to_message_chunk(chunk, default_class)

    hf_chat.parse_tool_call = _parse_tool_call_with_double_json
    hf_chat._convert_dict_to_message = _convert_dict_to_message_with_textual_tool_calls
    hf_chat._convert_chunk_to_message_chunk = _convert_chunk_to_message_chunk_with_textual_tool_calls
    hf_chat._slmreranker_textual_tool_patch_applied = True


def load_models(config):
    """
    Load LLM and SLM chat models based on the configuration.

    Supports backends:
      - HuggingFace remote
      - vLLM via OpenAI-compatible server
      - Hybrid (HF remote orchestrator + local vLLM specialists)

    Args:
        CONFIG (dict): Configuration dictionary with model settings.
            Example structure:
            {
                "models": {
                    "backend": "hybrid",
                    "temperature": 0,
                    "huggingface": {
                        "llm": {"model": "Qwen/Qwen3-14B", "task": "text-generation", "max_new_tokens": 4096},
                        "slm": {"model": "Qwen/Qwen3-8B", "task": "text-generation", "max_new_tokens": 4096}
                    },
                    "vllm": {
                        "llm": {"model": "Qwen/Qwen3-8B", "base_url": "...", "max_tokens": 2048},
                        "slm": {"model": "Qwen/Qwen3-4B", "base_url": "...", "max_tokens": 768}
                    },
                    "hybrid": {
                        "llm": {"model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "task": "text-generation", "max_new_tokens": 4096},
                        "slm": {"model": "Qwen/Qwen2.5-14B-Instruct", "base_url": "...", "max_tokens": 2048}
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

    if backend == Backend.HF_REMOTE:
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
            
            print(f"🧠 [ORCHESTRATOR] MODEL_LOADING name={model_name}")

            loaded_models.append(load_hf_remote(model_name, task, max_new_tokens, temperature))

        llm, slm = loaded_models

    elif backend == Backend.VLLM:
        _patch_openai_tool_call_parser()
        cfg = MODELS.get(Backend.VLLM)

        for model in models_to_load:
            m_cfg = cfg[model]
            if not m_cfg:
                raise ValueError(f"❌ Missing configuration for model '{model}' in backend '{backend}'")

            model_name = m_cfg["model"]
            base_url = m_cfg["base_url"]
            max_tokens = m_cfg["max_tokens"]
            api_key = m_cfg.get("api_key", "EMPTY")
            timeout_s = m_cfg.get("timeout_s", 600)

            if not all([model_name, base_url, max_tokens]):
                raise ValueError(f"❌ Missing keys for '{model}' in backend '{backend}'")

            print(f"🧠 [ORCHESTRATOR] MODEL_LOADING name={model_name}")
            loaded_models.append(
                load_vllm(
                    model_name,
                    base_url,
                    max_tokens,
                    temperature,
                    api_key=api_key,
                    timeout_s=timeout_s,
                )
            )

        llm, slm = loaded_models

    elif backend == Backend.HYBRID:
        _patch_hf_tool_call_parser()
        _patch_openai_tool_call_parser()

        hybrid_cfg = MODELS.get(Backend.HYBRID) or {}
        llm_cfg = hybrid_cfg.get("llm")
        slm_cfg = hybrid_cfg.get("slm")

        if not llm_cfg:
            raise ValueError("❌ Missing configuration for model 'llm' in backend 'hybrid'")
        if not slm_cfg:
            raise ValueError("❌ Missing configuration for model 'slm' in backend 'hybrid'")

        llm_model_name = llm_cfg["model"]
        llm_max_new_tokens = llm_cfg["max_new_tokens"]
        llm_task = llm_cfg["task"]
        if not all([llm_model_name, llm_max_new_tokens, llm_task]):
            raise ValueError("❌ Missing keys for 'llm' in backend 'hybrid'")

        print(
            f"🧠 [ORCHESTRATOR] MODEL_LOADING role=llm "
            f"provider=huggingface_remote name={llm_model_name}"
        )
        llm = load_hf_remote(
            llm_model_name,
            llm_task,
            llm_max_new_tokens,
            temperature,
        )

        slm_model_name = slm_cfg["model"]
        slm_base_url = slm_cfg["base_url"]
        slm_max_tokens = slm_cfg["max_tokens"]
        slm_api_key = slm_cfg.get("api_key", "EMPTY")
        slm_timeout_s = slm_cfg.get("timeout_s", 600)

        if not all([slm_model_name, slm_base_url, slm_max_tokens]):
            raise ValueError("❌ Missing keys for 'slm' in backend 'hybrid'")

        print(
            f"🧠 [ORCHESTRATOR] MODEL_LOADING role=slm "
            f"provider=vllm name={slm_model_name}"
        )
        slm = load_vllm(
            slm_model_name,
            slm_base_url,
            slm_max_tokens,
            temperature,
            api_key=slm_api_key,
            timeout_s=slm_timeout_s,
        )

        print(f"🧠 [ORCHESTRATOR] MODELS_LOADED backend={backend}")
        return llm, slm

    else:
        raise ValueError(f"❌ Unknown model backend: {backend}")
        
    print(f"🧠 [ORCHESTRATOR] MODELS_LOADED backend={backend}")
    return llm, slm
