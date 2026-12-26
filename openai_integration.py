# openai_integration.py
# OpenAI API integration for AI analysis

import base64
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from typing import Callable, Optional

import openai

from assist_mode import GUIDE_INSTRUCTIONS, GUIDE_MAX_OUTPUT_TOKENS, build_guide_prompt
from openai_config import (
    LMSTUDIO_BASE_URL,
    XAI_BASE_URL,
    is_grok_model,
    is_lmstudio_model,
    openai_config,
    pick_listed_lmstudio_model,
    pick_loaded_lmstudio_model,
    provider_label,
    uses_chat_completions,
)

_ERROR_REPLY_PREFIXES = (
    "OpenAI API error:",
    "Grok API error:",
    "LM Studio API error:",
    "Rate limit exceeded",
    "OpenAI is not configured",
    "Grok needs",
    "LM Studio is not answering",
    "LM Studio client was not created",
    "AI Analysis temporarily unavailable",
)


def fetch_credit_balance(model: str) -> Optional[str]:
    """Remaining-credit text for the model's provider, or None if unavailable.

    OpenAI has no balance endpoint for regular API keys (Admin keys read spend,
    not balance). xAI exposes prepaid balance through the management API, which
    needs a management key - not the inference API key.
    """
    if is_lmstudio_model(model):
        return "local"
    if not is_grok_model(model):
        return None
    mgmt = getattr(openai_config, "xai_management_key", None)
    if not mgmt:
        return "needs mgmt key"
    api_key = openai_config.xai_api_key
    if not api_key:
        return None
    try:
        request = urllib.request.Request(
            f"{XAI_BASE_URL}/api-key",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        team = json.loads(urllib.request.urlopen(request, timeout=8).read()).get("team_id")
        if not team:
            return None
        request = urllib.request.Request(
            f"https://management-api.x.ai/v1/billing/teams/{team}/prepaid/balance",
            headers={"Authorization": f"Bearer {mgmt}"},
        )
        data = json.loads(urllib.request.urlopen(request, timeout=8).read())
        cents = abs(int((data.get("total") or {}).get("val") or 0))
        return f"${cents / 100:.2f}"
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return None


def reply_is_error(text: str) -> bool:
    """A provider or limiter failure string, not an answer worth speaking."""
    return (text or "").lstrip().startswith(_ERROR_REPLY_PREFIXES)


class OpenAIAnalyzer:
    """OpenAI API integration for generating AI analysis."""

    def __init__(self):
        self.client = None
        self.rate_limit_tracker = {
            "request_times": [],
            "token_count": 0,
            "token_window_start": time.time(),
        }

        self._client_provider = None
        self._lmstudio_loaded_id = None
        self._speech_client = None
        if self._ensure_client():
            print(f"{self._client_provider} client initialized successfully")
        elif openai_config.is_configured() or openai_config.xai_is_configured():
            print("Model client was not created for the selected model")
        else:
            print("OpenAI not configured - using template fallback")

    def is_available(self) -> bool:
        if is_lmstudio_model(openai_config.model):
            return True
        return openai_config.is_configured() or openai_config.xai_is_configured()

    def _provider_name(self) -> str:
        if is_lmstudio_model(openai_config.model):
            return "lmstudio"
        if is_grok_model(openai_config.model):
            return "xai"
        return "openai"

    def _ensure_client(self) -> bool:
        """Point the client at OpenAI, xAI, or the LM Studio server."""
        provider = self._provider_name()
        if self.client is not None and self._client_provider == provider:
            if provider == "lmstudio":
                self._lmstudio_loaded_id = self._query_lmstudio_model()
            return True
        self.client = None
        self._client_provider = None
        try:
            if provider == "lmstudio":
                self.client = openai.OpenAI(
                    api_key=openai_config.lmstudio_api_key or "lm-studio",
                    base_url=LMSTUDIO_BASE_URL,
                    timeout=180.0,
                )
                self._lmstudio_loaded_id = self._query_lmstudio_model()
            elif provider == "xai":
                if not openai_config.xai_is_configured():
                    return False
                self.client = openai.OpenAI(
                    api_key=openai_config.xai_api_key,
                    base_url=XAI_BASE_URL,
                    timeout=90.0,
                )
            else:
                if not openai_config.is_configured():
                    return False
                self.client = openai.OpenAI(api_key=openai_config.api_key, timeout=90.0)
        except Exception as exc:
            print(f"Failed to initialize {provider} client: {exc}")
            self.client = None
            return False
        self._client_provider = provider
        return True

    def speech_client(self):
        """gpt-4o-mini-tts stays on OpenAI when the chat model is Grok or LM Studio."""
        from voice_output import TTS_USES_OPENAI

        if not TTS_USES_OPENAI:
            return self.client
        if not openai_config.is_configured():
            return None
        if self._speech_client is None:
            self._speech_client = openai.OpenAI(api_key=openai_config.api_key, timeout=60.0)
        return self._speech_client

    def _query_lmstudio_model(self) -> Optional[str]:
        """Ask the local server which model is loaded. None if it is down or empty."""
        origin = LMSTUDIO_BASE_URL.rstrip("/")
        if origin.endswith("/v1"):
            origin = origin[:-3]
        headers = {"Accept": "application/json"}
        if openai_config.lmstudio_api_key:
            headers["Authorization"] = f"Bearer {openai_config.lmstudio_api_key}"
        loaded = self._lmstudio_get_json(origin + "/api/v0/models", headers)
        if isinstance(loaded, dict):
            return pick_loaded_lmstudio_model(loaded.get("data") or [])
        listed = self._lmstudio_get_json(LMSTUDIO_BASE_URL.rstrip("/") + "/models", headers)
        if isinstance(listed, dict):
            return pick_listed_lmstudio_model(listed.get("data") or [])
        return None

    def _lmstudio_get_json(self, url: str, headers: dict) -> Optional[dict]:
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    def _check_rate_limits(self, estimated_tokens: int = 0) -> bool:
        now = time.time()
        minute_ago = now - 60

        self.rate_limit_tracker["request_times"] = [
            req_time
            for req_time in self.rate_limit_tracker["request_times"]
            if req_time > minute_ago
        ]

        if now - self.rate_limit_tracker["token_window_start"] > 60:
            self.rate_limit_tracker["token_count"] = 0
            self.rate_limit_tracker["token_window_start"] = now

        if len(self.rate_limit_tracker["request_times"]) >= openai_config.max_requests_per_minute:
            return False

        if self.rate_limit_tracker["token_count"] + estimated_tokens > openai_config.max_tokens_per_minute:
            return False

        return True

    def _record_request(self, tokens_used: int):
        now = time.time()
        self.rate_limit_tracker["request_times"].append(now)
        self.rate_limit_tracker["token_count"] += tokens_used

    def _request_model_id(self) -> str:
        if is_lmstudio_model(openai_config.model) and self._lmstudio_loaded_id:
            return self._lmstudio_loaded_id
        return openai_config.model

    def _get_cache_key(self, prompt: str, context: str) -> str:
        model_name = self._request_model_id()
        effort = openai_config.get_effective_reasoning_effort()
        content = f"{model_name}:{effort}:{prompt}:{context}"
        return hashlib.md5(content.encode()).hexdigest()

    def _build_responses_kwargs(
        self,
        prompt: str,
        stream: bool = False,
        image: Optional[tuple] = None,
        instructions: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
    ) -> dict:
        kwargs = {
            "model": openai_config.model,
            "instructions": instructions or openai_config.system_instructions,
            "input": self._responses_input(prompt, image),
            "max_output_tokens": max_output_tokens or openai_config.max_tokens,
            "store": False,
        }
        if stream:
            kwargs["stream"] = True

        if openai_config.is_current_model_reasoning():
            kwargs["reasoning"] = {"effort": openai_config.reasoning_effort}
            kwargs["text"] = {
                "format": {"type": "text"},
                "verbosity": openai_config.text_verbosity,
            }
        else:
            kwargs["temperature"] = openai_config.temperature

        return kwargs

    def _responses_input(self, prompt: str, image: Optional[tuple]):
        if not image:
            return prompt
        data, mime, detail = image
        data_url = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
        return [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": data_url, "detail": detail},
                ],
            }
        ]

    def _chat_user_content(self, prompt: str, image: Optional[tuple]):
        if not image:
            return prompt
        data, mime, detail = image
        data_url = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
        return [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url, "detail": detail}},
        ]

    def _build_chat_completions_kwargs(
        self,
        prompt: str,
        image: Optional[tuple] = None,
        instructions: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
    ) -> dict:
        kwargs = {
            "model": self._request_model_id(),
            "messages": [
                {"role": "system", "content": instructions or openai_config.system_instructions},
                {"role": "user", "content": self._chat_user_content(prompt, image)},
            ],
            "max_tokens": max_output_tokens or openai_config.max_tokens,
        }

        if is_lmstudio_model(openai_config.model):
            kwargs["temperature"] = openai_config.temperature
        elif is_grok_model(openai_config.model):
            kwargs["reasoning_effort"] = openai_config.get_effective_reasoning_effort()
        elif openai_config.is_current_model_reasoning():
            kwargs["reasoning_effort"] = openai_config.reasoning_effort
            kwargs["verbosity"] = openai_config.text_verbosity
        else:
            kwargs["temperature"] = openai_config.temperature

        return kwargs

    def _get_cached_response(self, cache_key: str) -> Optional[str]:
        if not openai_config.cache_responses:
            return None

        try:
            cache_file = os.path.join("cache", f"openai_{cache_key}.json")
            if os.path.exists(cache_file):
                with open(cache_file, "r", encoding="utf-8") as f:
                    cache_data = json.load(f)

                cache_time = datetime.fromisoformat(cache_data["timestamp"])
                if datetime.now() - cache_time < timedelta(hours=openai_config.cache_expiration_hours):
                    return cache_data["response"]
        except Exception as e:
            print(f"Error reading cache: {e}")

        return None

    def _cache_response(self, cache_key: str, response: str):
        if not openai_config.cache_responses:
            return

        try:
            os.makedirs("cache", exist_ok=True)
            cache_file = os.path.join("cache", f"openai_{cache_key}.json")
            cache_data = {
                "timestamp": datetime.now().isoformat(),
                "response": response,
            }
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_data, f)
        except Exception as e:
            print(f"Error caching response: {e}")

    def _calculate_cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = openai_config.get_model_pricing()
        input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
        output_cost = (completion_tokens / 1_000_000) * pricing["output"]
        return round(input_cost + output_cost, 6)

    def _debug(self, message: str):
        if os.getenv("VERBOSE", "").lower() in ("1", "true", "yes", "on"):
            print(message)

    def generate_topic_analysis(
        self,
        category: str,
        explanation: dict,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> tuple[str, float]:
        if not self.is_available():
            return self._get_fallback_topic_analysis(category, explanation), 0.0

        question_type = explanation.get("question_type", "troubleshooting")
        self._debug(
            f"OpenAI prompt generation - category: '{category}', question_type: '{question_type}'"
        )

        context_text = str(explanation.get("context", ""))
        boot_process_info = ""
        include_boot = "boot_process" in explanation and not (
            question_type in ("howto", "explain") and "boot" not in context_text.lower()
        )
        if include_boot:
            boot_process_info = f"\nBoot Process Details:\n{explanation.get('boot_process', '')}\n"

        if question_type == "howto":
            prompt = f"""
            Answer the user's question directly.

            User question:
            {context_text}

            Commands that may help:
            {explanation.get('commands', '')}

            Reply with the steps and commands that answer this question.
            Keep it short enough to read on one screen.
            Do not write a general essay about the topic.
            Do not explain unrelated parts of the system.
            """
            self._debug(f"Using {question_type} prompt for OpenAI API call")
            return self._make_api_call(prompt, f"topic:{category}", stream_callback)

        if question_type == "explain":
            prompt = f"""
            Explain the user's question directly.

            User question:
            {context_text}

            Notes that may help:
            {explanation.get('commands', '')}

            Use a few sentences and one short example if it helps.
            Do not write a five-part troubleshooting guide.
            Do not switch to a different tool or language than the one they asked about.
            """
            self._debug(f"Using {question_type} prompt for OpenAI API call")
            return self._make_api_call(prompt, f"topic:{category}", stream_callback)

        if question_type == "architecture":
            prompt = f"""
            You are a system architect. Analyze the following technical topic and provide architectural guidance:

            Topic: {explanation.get('title', category)}
            Summary: {explanation.get('summary', '')}
            Challenges: {explanation.get('challenges', '')}
            Commands: {explanation.get('commands', '')}
            {boot_process_info}
            User Question: {explanation.get('context', '')}

            Please provide architectural guidance focusing on:
            1. System architecture patterns and design principles
            2. Scalability and performance design strategies
            3. Component interaction and service boundaries
            4. Technology stack and tool recommendations
            5. Integration patterns and best practices
            6. Security architecture considerations
            7. Deployment and infrastructure patterns
            8. Fault tolerance and resilience patterns
            9. High availability and disaster recovery
            10. Compliance and regulatory considerations

            Format the response with clear architectural sections and design recommendations.
            """
        elif question_type == "security":
            prompt = f"""
            You are a security expert. Analyze the following technical topic and provide security guidance:

            Topic: {explanation.get('title', category)}
            Summary: {explanation.get('summary', '')}
            Challenges: {explanation.get('challenges', '')}
            Commands: {explanation.get('commands', '')}
            {boot_process_info}
            User Question: {explanation.get('context', '')}

            Please provide security guidance focusing on:
            1. Security architecture and design principles
            2. Threat modeling and risk assessment
            3. Access control and authentication strategies
            4. Data protection and encryption
            5. Network security considerations
            6. Compliance and regulatory requirements
            7. Security monitoring and incident response
            8. Vulnerability management
            9. Security testing and validation
            10. Security best practices and standards

            Format the response with clear security sections and actionable recommendations.
            """
        else:
            if openai_config.direct_answers:
                prompt = f"""
            Answer the user's question directly.

            Topic: {explanation.get('title', category)}
            Summary: {explanation.get('summary', '')}
            Commands: {explanation.get('commands', '')}
            User Question: {explanation.get('context', '')}

            Give the answer they asked for. Do not lecture, moralize, or pad it with a speech.
            """
                self._debug(f"Using {question_type} prompt for OpenAI API call")
                return self._make_api_call(prompt, f"topic:{category}", stream_callback)

            prompt = f"""
            Analyze the following technical topic and provide enhanced troubleshooting insights:

            Topic: {explanation.get('title', category)}
            Summary: {explanation.get('summary', '')}
            Challenges: {explanation.get('challenges', '')}
            Commands: {explanation.get('commands', '')}
            {boot_process_info}
            User Question: {explanation.get('context', '')}

            Please provide:
            1. Advanced insights and best practices
            2. Performance optimization strategies
            3. Common pitfalls and how to avoid them
            4. Recommended tools and monitoring approaches
            5. Next steps for implementation

            Format the response with clear sections and actionable advice.
            """

        self._debug(f"Using {question_type} prompt for OpenAI API call")
        return self._make_api_call(prompt, f"topic:{category}", stream_callback)

    def generate_troubleshooting_analysis(
        self,
        question: str,
        suggestions: dict,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> tuple[str, float]:
        if not self.is_available():
            return self._get_fallback_troubleshooting_analysis(question, suggestions), 0.0

        prompt = f"""
        Analyze this technical troubleshooting scenario and provide enhanced guidance:

        Question: {question}
        Current Approach: {suggestions.get('approach', '')}
        Steps: {suggestions.get('steps', '')}
        Commands: {suggestions.get('commands', '')}

        Please provide:
        1. Root cause analysis methodology
        2. Advanced diagnostic techniques
        3. Performance optimization strategies
        4. Prevention strategies for future issues
        5. Monitoring and alerting recommendations

        Focus on systematic debugging and long-term solutions.
        """

        return self._make_api_call(prompt, f"troubleshooting:{question[:50]}", stream_callback)

    def generate_screen_guide(
        self,
        transcript: str,
        capture_note: str,
        image: Optional[tuple] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
        history: str = "",
        memory: str = "",
        page_text: str = "",
        attached: str = "",
        instructions: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        screen_text: str = "",
    ) -> tuple[str, float]:
        """Conversational reply. image is (bytes, mime, detail) or None."""
        if not self.is_available():
            return "OpenAI is not configured. Voice and vision need an API key.", 0.0

        guide_text = instructions or GUIDE_INSTRUCTIONS
        output_tokens = max_output_tokens or GUIDE_MAX_OUTPUT_TOKENS
        prompt = build_guide_prompt(
            transcript,
            capture_note,
            history=history,
            memory=memory,
            page_text=page_text,
            attached=attached,
            screen_text=screen_text,
        )
        text, cost = self._make_api_call(
            prompt,
            "guide",
            stream_callback,
            image=image,
            instructions=guide_text,
            max_output_tokens=output_tokens,
            use_cache=False,
            use_fallback=False,
        )
        if image and text.startswith("OpenAI API error:") and _image_request_rejected(text):
            print(f"Vision request rejected, retrying once: {text}")
            retry_image = _retry_image(image, text)
            text, cost = self._make_api_call(
                prompt,
                "guide-retry",
                stream_callback,
                image=retry_image,
                instructions=guide_text,
                max_output_tokens=output_tokens,
                use_cache=False,
                use_fallback=False,
            )
        return text, cost

    def _extract_response_text(self, response) -> str:
        if hasattr(response, "output_text") and response.output_text:
            return response.output_text

        text_parts = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) == "message":
                for content in getattr(item, "content", []) or []:
                    if getattr(content, "type", None) == "output_text":
                        text_parts.append(content.text)
        return "".join(text_parts)

    def _make_responses_api_call(
        self,
        prompt: str,
        stream_callback: Optional[Callable[[str], None]],
        image: Optional[tuple] = None,
        instructions: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
    ) -> tuple[str, float, int]:
        use_stream = openai_config.stream_responses and stream_callback is not None

        if use_stream:
            stream = self.client.responses.create(
                **self._build_responses_kwargs(
                    prompt,
                    stream=True,
                    image=image,
                    instructions=instructions,
                    max_output_tokens=max_output_tokens,
                ),
            )

            ai_response = ""
            for event in stream:
                event_type = getattr(event, "type", "")
                if event_type == "response.output_text.delta":
                    delta = getattr(event, "delta", "")
                    if delta:
                        ai_response += delta
                        stream_callback(ai_response)
                elif event_type == "response.completed":
                    usage = getattr(getattr(event, "response", None), "usage", None)
                    if usage:
                        cost = self._calculate_cost(
                            getattr(usage, "input_tokens", 0),
                            getattr(usage, "output_tokens", 0),
                        )
                        total_tokens = getattr(usage, "total_tokens", 0)
                        return ai_response, cost, total_tokens

            estimated_tokens = max(len(prompt.split()), len(ai_response.split())) + 100
            return ai_response, 0.0, estimated_tokens

        response = self.client.responses.create(
            **self._build_responses_kwargs(
                prompt,
                stream=False,
                image=image,
                instructions=instructions,
                max_output_tokens=max_output_tokens,
            ),
        )

        ai_response = self._extract_response_text(response)
        usage = response.usage
        cost = self._calculate_cost(usage.input_tokens, usage.output_tokens)
        return ai_response, cost, usage.total_tokens

    def _make_chat_completions_call(
        self,
        prompt: str,
        image: Optional[tuple] = None,
        instructions: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
    ) -> tuple[str, float, int]:
        response = self.client.chat.completions.create(
            **self._build_chat_completions_kwargs(
                prompt,
                image=image,
                instructions=instructions,
                max_output_tokens=max_output_tokens,
            ),
        )

        ai_response = response.choices[0].message.content or ""
        usage = response.usage
        prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
        completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        total_tokens = getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        cost = self._calculate_cost(prompt_tokens, completion_tokens)
        return ai_response, cost, total_tokens

    def _make_api_call(
        self,
        prompt: str,
        context: str,
        stream_callback: Optional[Callable[[str], None]] = None,
        image: Optional[tuple] = None,
        instructions: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        use_cache: bool = True,
        use_fallback: bool = True,
    ) -> tuple[str, float]:
        if image is not None:
            use_cache = False

        if not self._ensure_client():
            if is_lmstudio_model(openai_config.model):
                return "LM Studio client was not created.", 0.0
            if is_grok_model(openai_config.model):
                return (
                    "Grok needs a grok = line in ai_provider_keys.txt, or the XAI_API_KEY environment variable.",
                    0.0,
                )
            return "OpenAI is not configured. Voice and vision need an API key.", 0.0

        if is_lmstudio_model(openai_config.model) and not self._lmstudio_loaded_id:
            return (
                "LM Studio is not answering at "
                + LMSTUDIO_BASE_URL
                + ". Start the local server and load a model.",
                0.0,
            )

        if not self._check_rate_limits(estimated_tokens=openai_config.max_tokens):
            return "Rate limit exceeded. Please wait before making more requests.", 0.0

        cache_key = self._get_cache_key(prompt, context)
        if use_cache:
            cached_response = self._get_cached_response(cache_key)
            if cached_response:
                if stream_callback:
                    stream_callback(cached_response)
                return cached_response, 0.0

        try:
            use_responses = openai_config.use_responses_api and not uses_chat_completions(
                openai_config.model
            )
            if use_responses:
                ai_response, cost, total_tokens = self._make_responses_api_call(
                    prompt,
                    stream_callback,
                    image=image,
                    instructions=instructions,
                    max_output_tokens=max_output_tokens,
                )
            else:
                ai_response, cost, total_tokens = self._make_chat_completions_call(
                    prompt,
                    image=image,
                    instructions=instructions,
                    max_output_tokens=max_output_tokens,
                )
                if stream_callback:
                    stream_callback(ai_response)

            self._record_request(total_tokens)
            if use_cache:
                self._cache_response(cache_key, ai_response)
            return ai_response, cost

        except Exception as e:
            error_text = str(e).lower()
            name = provider_label(openai_config.model)
            print(f"{name} API error: {e}")
            if "temperature" in error_text and openai_config.is_current_model_reasoning():
                print(
                    "Hint: GPT-5/GPT-6 reasoning models do not support temperature; "
                    "use OPENAI_REASONING_EFFORT and OPENAI_TEXT_VERBOSITY instead."
                )
            if (
                use_fallback
                and openai_config.use_fallback_on_error
                and not is_lmstudio_model(openai_config.model)
            ):
                return self._get_fallback_response(prompt, context), 0.0
            return f"{name} API error: {str(e)}", 0.0

    def _get_fallback_response(self, prompt: str, context: str) -> str:
        if openai_config.fallback_to_template:
            return self._get_template_response(context)
        return "AI Analysis temporarily unavailable. Please check your OpenAI configuration."

    def _get_template_response(self, context: str) -> str:
        if "topic:" in context:
            category = context.replace("topic:", "")
            return f"""
AI-Enhanced Analysis: {category.title()}

Advanced Insights:
- This topic is commonly encountered in {category} environments
- Key performance indicators to monitor
- Best practices for optimization

Advanced Commands:
- Performance monitoring: htop, iostat, netstat
- Debugging: strace, gdb, valgrind
- Log analysis: grep, awk, sed

Common Pitfalls:
- Memory leaks and resource management
- Security vulnerabilities to watch for
- Performance bottlenecks

Next Steps:
- Consider implementing monitoring
- Review security best practices
- Plan for scalability

AI Suggestion:
Based on the topic '{category}', consider exploring related technologies and implementing automated testing and monitoring solutions.
            """
        return """
AI Troubleshooting Analysis

Question Analysis:
- Detected question type: Technical troubleshooting
- Complexity level: Intermediate to Advanced

AI-Enhanced Approach:
- Systematic debugging methodology
- Root cause analysis techniques
- Performance optimization strategies

Advanced Diagnostics:
- Log analysis with grep, awk, sed
- System monitoring with htop, iostat
- Network analysis with netstat, tcpdump

Quick Wins:
- Check system resources first
- Verify configuration files
- Test with minimal configuration

Long-term Solutions:
- Implement monitoring and alerting
- Document the resolution process
- Create runbooks for future reference

AI Recommendation: Consider implementing automated testing and monitoring to prevent similar issues in the future.
            """

    def _get_fallback_topic_analysis(self, category: str, explanation: dict) -> str:
        return self._get_template_response(f"topic:{category}")

    def _get_fallback_troubleshooting_analysis(self, question: str, suggestions: dict) -> str:
        return self._get_template_response("troubleshooting")


def _image_request_rejected(message: str) -> bool:
    lowered = message.lower()
    markers = (
        "image",
        "dimension",
        "pixel",
        "payload",
        "too large",
        "maximum",
        "detail",
        "unsupported",
    )
    return any(marker in lowered for marker in markers)


def _retry_image(image: tuple, message: str) -> tuple:
    """One smaller or lower-detail retry after the API rejects the first image."""
    data, mime, detail = image
    lowered = message.lower()
    if "detail" in lowered or "original" in lowered:
        return data, mime, "high"
    from image_payload import shrink_to_long_side

    shrunk = shrink_to_long_side(data, 2048, openai_config.model)
    return shrunk.data, shrunk.mime, shrunk.detail


openai_analyzer = OpenAIAnalyzer()
