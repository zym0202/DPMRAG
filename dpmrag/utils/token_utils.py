from typing import Protocol, List
import tiktoken

tiktoken


class token_counter(Protocol):
    def __init__(self, model_name: str):
        self.model_name = model_name

    def __call__(self, text: str) -> int:
        ...


class tiktoken_counter(token_counter):
    def __init__(self, model_name: str):
        self.tokenizer = tiktoken.encoding_for_model(model_name)
        self.token_limit_bound = 128000

    def encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text)

    def token_limit(self, text: str) -> bool:

        return len(self.encode(text)) > self.token_limit_bound

    def __call__(self, text: str) -> int:
        return len(self.encode(text))


def get_token_counter(model_name: str) -> token_counter:

    model_name = model_name.lower()

    if "gpt" in model_name:
        return tiktoken_counter(model_name)
    elif "gemini" in model_name:
        token = tiktoken_counter("gpt-4o")
        token.token_limit_bound = 1280000
        return token
    elif "qwen" in model_name:
        token = tiktoken_counter("gpt-4o")
        token.token_limit_bound = 1280000
        return token

    else:
        raise ValueError(f"Unsupported model {model_name}")
