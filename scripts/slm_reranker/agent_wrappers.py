import json
import time
from requests.exceptions import ReadTimeout, ConnectionError, SSLError, ChunkedEncodingError
from huggingface_hub.utils import HfHubHTTPError
from langchain.tools import tool
from utils import (
    classify_ranked_items_validation_errors,
    extract_ranked_items_from_text,
    validate_ranked_items,
)

try:
    from openai import APITimeoutError as OpenAIAPITimeoutError
    from openai import APIConnectionError as OpenAIAPIConnectionError
    from openai import APIStatusError as OpenAIAPIStatusError
    OPENAI_TRANSIENT_EXCEPTIONS = (
        OpenAIAPITimeoutError,
        OpenAIAPIConnectionError,
        OpenAIAPIStatusError,
    )
    OPENAI_TIMEOUT_EXCEPTIONS = (OpenAIAPITimeoutError,)
    OPENAI_NETWORK_EXCEPTIONS = (OpenAIAPIConnectionError,)
except Exception:
    OPENAI_TRANSIENT_EXCEPTIONS = ()
    OPENAI_TIMEOUT_EXCEPTIONS = ()
    OPENAI_NETWORK_EXCEPTIONS = ()

TRANSIENT_REQUEST_EXCEPTIONS = (
    ReadTimeout,
    TimeoutError,
    ConnectionError,
    SSLError,
    ChunkedEncodingError,
    HfHubHTTPError,
    json.JSONDecodeError,
) + OPENAI_TRANSIENT_EXCEPTIONS


ENABLE_SPECIALIST_VALIDATION_RETRIES = False
SPECIALIST_REQUEST_BACKOFF_BASE_S = 5


def _classify_endpoint_error_label(error) -> str | None:
    """Return a stable endpoint-family label for transient remote/provider errors."""
    status = getattr(error, "response", None)
    status_code = getattr(status, "status_code", None)
    if status_code is None:
        status_code = getattr(error, "status_code", None)

    if isinstance(error, (ReadTimeout, TimeoutError) + OPENAI_TIMEOUT_EXCEPTIONS):
        return "timeout"
    if isinstance(error, (ConnectionError, SSLError, ChunkedEncodingError) + OPENAI_NETWORK_EXCEPTIONS):
        return "network"
    if status_code is not None and 500 <= status_code < 600:
        return "server_5xx"
    if isinstance(error, json.JSONDecodeError):
        return "provider_json_decode"
    return None

def create_agent_wrappers(
    specialist_agents: dict,
    validated_output_cache: dict | None = None,
    error_counter=None,
) -> list:
    """
    Wrap each specialist agent as a LangChain tool.

    Args:
        specialist_agents (dict): mapping of agent_name -> agent instance
        validated_output_cache (dict | None): per-user cache for validated wrapper outputs

    Returns:
        list: list of tool-wrapped specialist agents
    """
    specialist_tools = []
    if validated_output_cache is None:
        validated_output_cache = {}

    for agent_name, agent in specialist_agents.items():
        tool_name = f"{agent_name}_wrapper"

        def make_tool(agent, agent_name=agent_name, tool_name=tool_name):
            def _error_response(error_type: str, message: str, labels: list[str] | None = None) -> str:
                """Return a machine-readable wrapper failure payload."""
                payload = {"type": error_type, "message": message}
                if labels:
                    payload["labels"] = labels
                return json.dumps({"error": payload}, ensure_ascii=False)

            def _record_wrapper_error(
                request_payload,
                error_family: str,
                error_label: str,
                related_entity: str | None = None,
            ) -> None:
                """Record a wrapper-scoped error count when a callback is available."""
                if error_counter is None:
                    return
                request_context = _extract_request_context(request_payload)
                user_id_value = request_context[0] if request_context is not None else "-"
                error_counter(
                    user=user_id_value,
                    entity_name=tool_name,
                    error_family=error_family,
                    error_label=error_label,
                    related_entity=related_entity,
                )

            def _extract_expected_items(request_payload) -> list[str] | None:
                """Best-effort extraction of the subset items expected in the specialist output."""
                if isinstance(request_payload, dict):
                    items = request_payload.get("items")
                    if isinstance(items, list):
                        return [str(item).strip() for item in items if str(item).strip()]
                    return None

                if isinstance(request_payload, str):
                    try:
                        parsed_payload = json.loads(request_payload)
                    except json.JSONDecodeError:
                        return None
                    return _extract_expected_items(parsed_payload)

                return None

            def _extract_request_context(request_payload) -> tuple[str, list[str]] | None:
                """Extract the cacheable user_id/items tuple from a wrapper request payload."""
                if isinstance(request_payload, dict):
                    user_id_value = request_payload.get("user_id")
                    items = request_payload.get("items")
                    if user_id_value is None or not isinstance(items, list):
                        return None
                    normalized_user_id = str(user_id_value).strip()
                    normalized_items = [str(item).strip() for item in items if str(item).strip()]
                    if not normalized_user_id or not normalized_items:
                        return None
                    return normalized_user_id, normalized_items

                if isinstance(request_payload, str):
                    try:
                        parsed_payload = json.loads(request_payload)
                    except json.JSONDecodeError:
                        return None
                    return _extract_request_context(parsed_payload)

                return None

            def _build_cache_key(request_payload) -> tuple[str, str, tuple[str, ...]] | None:
                """Build a stable cache key for a validated wrapper output."""
                request_context = _extract_request_context(request_payload)
                if request_context is None:
                    return None
                normalized_user_id, normalized_items = request_context
                return tool_name, normalized_user_id, tuple(normalized_items)

            def _build_messages(
                request_text: str,
                validation_feedback: str | None = None,
                expected_items: list[str] | None = None,
            ) -> list[dict]:
                """Build the message list for the specialist agent call."""
                messages = [{"role": "user", "content": request_text}]
                if validation_feedback:
                    expected_items_text = json.dumps(expected_items, ensure_ascii=False) if expected_items else "[]"
                    expected_count = len(expected_items) if expected_items else 0
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response was invalid. "
                                f"Issue: {validation_feedback}. "
                                'Return only valid JSON with the schema {"ranked_items": [...]} '
                                f"containing exactly {expected_count} item IDs. "
                                "Use ALL and ONLY the following allowed item IDs exactly once: "
                                f"{expected_items_text}. "
                                "Do not use item IDs mentioned anywhere else."
                            ),
                        }
                    )
                return messages

            @tool(name_or_callable=tool_name)
            def _tool(
                request: str | None = None,
                user_id: str | None = None,
                items: list[str] | None = None,
            ) -> str:
                """Wrapper tool to invoke the specialist agent."""
                if request is None:
                    if user_id is None or items is None:
                        return _error_response("missing_request_payload", f"Error invoking {agent_name}: missing request payload")
                    request_payload = {"user_id": user_id, "items": items}
                else:
                    request_payload = request

                expected_items = _extract_expected_items(request_payload)
                cache_key = _build_cache_key(request_payload)

                if isinstance(request_payload, list):
                    request_text = ", ".join(str(item) for item in request_payload)
                elif isinstance(request_payload, dict):
                    request_text = json.dumps(request_payload, ensure_ascii=False)
                elif not isinstance(request_payload, str):
                    request_text = str(request_payload)
                else:
                    request_text = request_payload

                if cache_key is not None:
                    cached_response = validated_output_cache.get(cache_key)
                    if cached_response is not None:
                        print(
                            f"🤖 [SPECIALIST] WRAPPER_CACHE_HIT agent={agent_name} "
                            f"user={cache_key[1]} items={len(cache_key[2])}"
                        )
                        return cached_response

                max_request_retries = 10
                max_validation_retries = 10
                effective_validation_retries = max_validation_retries if ENABLE_SPECIALIST_VALIDATION_RETRIES else 1
                base_backoff_s = SPECIALIST_REQUEST_BACKOFF_BASE_S
                backoff_s = base_backoff_s
                request_attempts = 0
                validation_attempts = 0
                validation_feedback = None

                while True:
                    try:
                        print(f"🤖 [SPECIALIST] WRAPPER_CALL agent={agent_name} request={request_text}")
                        result = agent.invoke({
                            "messages": _build_messages(request_text, validation_feedback, expected_items)
                        })
                        final_message = result["messages"][-1]
                        result_text = getattr(final_message, "text", None)
                        if result_text is None:
                            result_text = getattr(final_message, "content", "")
                        if not isinstance(result_text, str):
                            result_text = str(result_text)

                        if expected_items:
                            ranked_items = extract_ranked_items_from_text(
                                result_text,
                                len(expected_items),
                                allowed_items=expected_items,
                                allow_id_fallback=False,
                                truncate_to_max_items=False,
                            )
                            is_valid, invalid_reasons = validate_ranked_items(
                                expected_items,
                                ranked_items,
                                len(expected_items),
                            )
                            if is_valid:
                                normalized_response = json.dumps({"ranked_items": ranked_items}, ensure_ascii=False)
                                if cache_key is not None:
                                    validated_output_cache[cache_key] = normalized_response
                                return normalized_response

                            validation_attempts += 1
                            validation_labels = classify_ranked_items_validation_errors(
                                expected_items,
                                ranked_items,
                                len(expected_items),
                            )
                            validation_feedback = "; ".join(invalid_reasons)
                            print(
                                f"⚠️ [SPECIALIST] WRAPPER_INVALID_OUTPUT agent={agent_name} "
                                f"attempt={validation_attempts}/{effective_validation_retries} "
                                f"reason=\"{validation_feedback}\" "
                                f"labels=\"{', '.join(validation_labels) if validation_labels else '-'}\""
                            )
                            invalid_response = json.dumps({"ranked_items": ranked_items}, ensure_ascii=False)
                            if not ENABLE_SPECIALIST_VALIDATION_RETRIES:
                                return invalid_response
                            if not ENABLE_SPECIALIST_VALIDATION_RETRIES or validation_attempts >= effective_validation_retries:
                                break
                            continue

                        return result_text
                    except TRANSIENT_REQUEST_EXCEPTIONS as e:
                        request_attempts += 1
                        status = getattr(e, "response", None)
                        status_code = getattr(status, "status_code", None)
                        if status_code is None:
                            status_code = getattr(e, "status_code", None)
                        is_server_error = status_code is not None and 500 <= status_code < 600
                        is_timeout = isinstance(e, (ReadTimeout, TimeoutError) + OPENAI_TIMEOUT_EXCEPTIONS)
                        is_network = isinstance(e, (ConnectionError, SSLError, ChunkedEncodingError) + OPENAI_NETWORK_EXCEPTIONS)
                        is_malformed_provider_response = isinstance(e, json.JSONDecodeError)
                        if not is_timeout and not is_server_error and not is_network and not is_malformed_provider_response:
                            print(
                                f"❌ [SPECIALIST] WRAPPER_GIVEUP_REQUEST agent={agent_name} "
                                f"attempts={request_attempts} error={type(e).__name__} message=\"{e}\""
                            )
                            return _error_response("request_error", f"Error invoking {agent_name}: {e}")
                        endpoint_label = _classify_endpoint_error_label(e)
                        if endpoint_label is not None:
                            _record_wrapper_error(request_payload, "endpoint", endpoint_label)
                        if request_attempts >= max_request_retries:
                            print(
                                f"❌ [SPECIALIST] WRAPPER_GIVEUP_REQUEST agent={agent_name} "
                                f"attempts={max_request_retries} error={type(e).__name__} message=\"{e}\""
                            )
                            return _error_response(
                                "request_error",
                                (
                                    f"Request error invoking {agent_name} after "
                                    f"{max_request_retries} attempts: {type(e).__name__}: {e}"
                                ),
                            )
                        print(
                            f"⚠️ [SPECIALIST] WRAPPER_REQUEST_RETRY agent={agent_name} "
                            f"attempt={request_attempts}/{max_request_retries} "
                            f"error={type(e).__name__} retry_in_s={backoff_s}"
                        )
                        time.sleep(backoff_s)
                        backoff_s *= 2
                    except Exception as e:
                        print(
                            f"❌ [SPECIALIST] WRAPPER_UNEXPECTED_ERROR agent={agent_name} "
                            f"error={type(e).__name__} message=\"{e}\""
                        )
                        return _error_response(
                            "unexpected_error",
                            f"Unexpected error invoking {agent_name}: {type(e).__name__}: {e}",
                        )

                if expected_items and validation_attempts >= effective_validation_retries:
                    print(
                        f"❌ [SPECIALIST] WRAPPER_GIVEUP_VALIDATION agent={agent_name} "
                        f"attempts={effective_validation_retries} reason=\"{validation_feedback}\""
                    )
                    return _error_response(
                        "invalid_ranked_items",
                        (
                            f"Invalid output from {agent_name} after "
                            f"{effective_validation_retries} validation attempts: {validation_feedback}"
                        ),
                        labels=classify_ranked_items_validation_errors(
                            expected_items,
                            ranked_items if 'ranked_items' in locals() else [],
                            len(expected_items),
                        ),
                    )

                if expected_items and validation_attempts > 0:
                    return _error_response(
                        "invalid_ranked_items",
                        f"Invalid output from {agent_name}: {validation_feedback}",
                        labels=classify_ranked_items_validation_errors(
                            expected_items,
                            ranked_items if 'ranked_items' in locals() else [],
                            len(expected_items),
                        ),
                    )

                print(
                    f"❌ [SPECIALIST] WRAPPER_GIVEUP_NO_RESULT agent={agent_name} "
                    f"request_attempts={request_attempts} validation_attempts={validation_attempts}"
                )
                return _error_response(
                    "request_error",
                    (
                        f"Request loop ended for {agent_name} without a valid response "
                        f"after {request_attempts} request attempts and "
                        f"{validation_attempts} validation attempts."
                    ),
                )

            return _tool

        t = make_tool(agent)
        t.__name__ = tool_name
        specialist_tools.append(t)

    return specialist_tools
