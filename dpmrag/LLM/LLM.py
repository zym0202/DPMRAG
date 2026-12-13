from .local_embedding import configure_embedding_model, get_embedding_model
from LLM.LLM_base import (
    LLM_message,
    ModelConfig,
    LLMOutput,
    Embedding_message,
    Embedding_output,
    LLMBase,
    Gemini_content,
)
from google.api_core.exceptions import (
    ResourceExhausted,
    TooManyRequests,
    InternalServerError,
)
from json import JSONDecodeError
from opelog.error import error_handler, error_handler_async
from openai import RateLimitError, Timeout, APIConnectionError
from openai.types.chat import ChatCompletionMessageParam
from typing import Optional
from utils.lazy_import import LazyImport
import asyncio
import backoff
import json
import os

OpenAI = LazyImport("openai", "OpenAI")
AzureOpenAI = LazyImport("openai", "AzureOpenAI")
AsyncOpenAI = LazyImport("openai", "AsyncOpenAI")
AsyncAzureOpenAI = LazyImport("openai", "AsyncAzureOpenAI")
genai = LazyImport("google.genai")


class ModelBackend(LLMBase):
    def __init__(
        self, model_name: str, api_keys: str | None, config: ModelConfig | None = None
    ) -> None:
        super().__init__(model_name, api_keys, config)

    def extract_config(self, config: ModelConfig) -> ModelConfig:
        return config

    def predict(self, input: LLM_message) -> LLMOutput:
        response = self.API_client(input)
        return response

    async def predict_async(self, input: LLM_message) -> LLMOutput:
        response = await self.API_client_async(input)
        return response

    def API_client(self, input: LLM_message) -> LLMOutput:
        pass

    async def API_client_async(self, input: LLM_message) -> LLMOutput:
        pass


class localLLM(ModelBackend):
    def __init__(
        self,
        model_name: str,
        api_keys: Optional[str] = None,
        config: Optional[ModelConfig] = None,
    ) -> None:
        super().__init__(model_name, api_keys, config)

        self.base_url = self.config.get("base_url", "http://localhost:11434/v1/")
        self.api_key = self.api_keys or os.getenv("OPENAI_API_KEY", "ollama")

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.client_async = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

        self.model_config = self.extract_config(self.config)

    def extract_config(self, config: ModelConfig) -> ModelConfig:
        """Extract model request parameters."""
        return {
            "temperature": config.get("temperature", 0.0),
            "max_tokens": config.get("max_tokens", 10000),
            "reasoning_effort": config.get(
                "reasoning_effort",
                "none",
            ),
        }

    def API_client(self, input: LLM_message) -> LLMOutput:
        """Perform a synchronous request."""
        messages = self._format_messages(input)
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            **self.model_config,
        )
        return response.choices[0].message.content

    async def API_client_async(self, input: LLM_message) -> LLMOutput:
        """Perform an asynchronous request."""
        messages = self._format_messages(input)
        response = await self.client_async.chat.completions.create(
            model=self.model_name,
            messages=messages,
            **self.model_config,
        )
        return response.choices[0].message.content

    def _format_messages(self, input: LLM_message) -> list[ChatCompletionMessageParam]:
        """Format input as OpenAI chat messages."""
        messages = []

        input_content = input["query"] + " /no_think"

        if input.get("system_prompt"):
            system_content = input["system_prompt"] + " /no_think"
            messages.append({"role": "system", "content": system_content})

        messages.append({"role": "user", "content": input_content})
        return messages


class localEmbedding(ModelBackend):
    """Reuse the configured local encoder for synchronous and asynchronous batches."""

    def __init__(self, model_name, api_keys=None, config=None):
        super().__init__(model_name, api_keys, config)
        configure_embedding_model(model_name)
        self.model = get_embedding_model(model_name)

    def API_client(self, input):
        return self.model.encode(input, show_progress_bar=False).tolist()

    async def API_client_async(self, input):
        return await asyncio.to_thread(self.API_client, input)


class OpenAI_Embedding(ModelBackend):
    def __init__(
        self, model_name: str, api_keys: str | None, Config: ModelConfig | None
    ) -> None:
        super().__init__(model_name, api_keys, Config)
        base_url = Config.get("base_url", "https://api.openai.com/v1/")
        if api_keys is None:
            api_keys = os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_keys, base_url=base_url)
        self.client_async = AsyncOpenAI(api_key=api_keys)

    @backoff.on_exception(
        backoff.expo,
        [RateLimitError, Timeout, APIConnectionError],
        max_time=30,
        max_tries=4,
    )
    def _create_embedding(self, input: Embedding_message) -> Embedding_output:
        response = self.client.embeddings.create(model=self.model_name, input=input)
        return [res.embedding for res in response.data]

    @error_handler
    def API_client(self, input: Embedding_message) -> Embedding_output:
        response = self._create_embedding(input)

        return response

    @backoff.on_exception(
        backoff.expo,
        [RateLimitError, Timeout, APIConnectionError],
        max_time=30,
        max_tries=4,
    )
    async def _create_embedding_async(
        self, input: Embedding_message
    ) -> Embedding_output:
        response = await self.client_async.embeddings.create(
            model=self.model_name, input=input
        )
        return [res.embedding for res in response.data]

    @error_handler_async
    async def API_client_async(self, input: Embedding_message) -> Embedding_output:
        response = await self._create_embedding_async(input)
        return response


class Gemini(ModelBackend):
    def __init__(
        self, model_name: str, api_keys: str | None, Config: ModelConfig | None
    ) -> None:

        super().__init__(model_name, api_keys)
        if api_keys is None:
            api_keys = os.getenv("GOOGLE_API_KEY")

        self.client = genai.Client(api_key=api_keys)
        self.config = self.extract_config(Config)

    def extract_config(self, config: ModelConfig) -> ModelConfig:
        options = {
            "max_tokens": config.get("max_tokens", 10000),
            "temperature": config.get("temperature", 0.0),
        }
        return options

    @backoff.on_exception(
        backoff.expo,
        [ResourceExhausted, TooManyRequests, InternalServerError, JSONDecodeError],
        max_time=30,
        max_tries=4,
    )
    def _create_completion(self, messages, response_format=None):

        params = {
            "model": self.model_name,
            "contents": messages,
        }
        if response_format:

            config = genai.types.GenerateContentConfig(
                temperature=self.config.get("temperature", 0.0),
                max_output_tokens=self.config.get("max_tokens", 10000),
                response_mime_type="application/json",
                response_schema=response_format,
            )
            response = self.client.models.generate_content(**params, config=config)
            json_response = response.text
            json_response = json.loads(json_response)
            return json_response
        else:

            config = genai.types.GenerateContentConfig(
                temperature=self.config.get("temperature", 0.0),
                max_output_tokens=self.config.get("max_tokens", 10000),
            )
            response = self.client.models.generate_content(**params, config=config)
            return response.text

    @backoff.on_exception(
        backoff.expo,
        (ResourceExhausted, TooManyRequests, InternalServerError, JSONDecodeError),
        max_time=30,
        max_tries=4,
    )
    async def _create_completion_async(self, messages, response_format=None):

        params = {
            "model": self.model_name,
            "contents": messages,
        }
        if response_format:
            config = genai.types.GenerateContentConfig(
                temperature=self.config.get("temperature", 0.0),
                max_output_tokens=self.config.get("max_tokens", 10000),
                response_mime_type="application/json",
                response_schema=response_format,
            )
            response = await self.client.aio.models.generate_content(
                **params, config=config
            )
            json_response = response.text
            json_response = json.loads(json_response)
            return json_response

        else:
            config = genai.types.GenerateContentConfig(
                temperature=self.config.get("temperature", 0.0),
                max_output_tokens=self.config.get("max_tokens", 10000),
            )
            response = await self.client.aio.models.generate_content(
                **params, config=config
            )
            return response.text

    @error_handler
    def API_client(self, input: LLM_message) -> LLMOutput:

        messages = self.messages(input)
        response = self._create_completion(messages, input.get("response_format"))

        return response

    @error_handler_async
    async def API_client_async(self, input: LLM_message) -> LLMOutput:

        messages = self.messages(input)

        response = await self._create_completion_async(
            messages, input.get("response_format")
        )

        return response

    def messages(self, input: LLM_message) -> Gemini_content:

        query = ""
        if input.get("system_prompt"):
            query = "system_prompt:\n" + input["system_prompt"]
        query = query + "\nquery:\n" + input["query"]
        content = [query]
        return content


class Gemini_Embedding(ModelBackend):
    def __init__(
        self, model_name: str, api_keys: str | None, Config: ModelConfig | None
    ) -> None:
        super().__init__(model_name, api_keys, Config)
        if api_keys is None:
            api_keys = os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=api_keys)

    @backoff.on_exception(
        backoff.expo,
        [ResourceExhausted, TooManyRequests, InternalServerError],
        max_time=30,
        max_tries=4,
    )
    def _create_embedding(self, input: Embedding_message) -> Embedding_output:
        response = self.client.models.embed_content(
            model=self.model_name, contents=input
        )
        return [res.values for res in response.embeddings]

    @error_handler
    def API_client(self, input: Embedding_message) -> Embedding_output:
        response = self._create_embedding(input)
        return response

    @backoff.on_exception(
        backoff.expo,
        [ResourceExhausted, TooManyRequests, InternalServerError],
        max_time=30,
        max_tries=4,
    )
    async def _create_embedding_async(
        self, input: Embedding_message
    ) -> Embedding_output:
        response = await self.client.aio.models.embed_content(
            model=self.model_name, contents=input
        )
        return [res.values for res in response.embeddings]

    @error_handler_async
    async def API_client_async(self, input: Embedding_message) -> Embedding_output:
        response = await self._create_embedding_async(input)
        return response
