from .token_utils import get_token_counter
from typing import List
import tiktoken


class SemanticTextSplitter:
    def __init__(self, chunk_size: int = 1048, model_name: str = "gpt-4o-mini"):
        """
        Initialize the text splitter with chunk size and model name parameters.
        """
        self.chunk_size = chunk_size

        if model_name in ["gpt-oss:20b", "gpt-oss"]:

            tokenizer = tiktoken.get_encoding("cl100k_base")
            self.token_counter = lambda text: len(tokenizer.encode(text))
        else:
            self.token_counter = get_token_counter(model_name)

    def split(self, text: str) -> List[str]:
        """
        Split text into chunks based on both token count and semantic boundaries.
        """
        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:

            end = start + self.chunk_size * 4
            if end > text_len:
                end = text_len

            current_chunk = text[start:end]

            while self.token_counter(current_chunk) > self.chunk_size and start < end:

                boundaries = ["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";"]
                semantic_end = end

                for boundary in boundaries:
                    boundary_pos = current_chunk.rfind(boundary)
                    if boundary_pos != -1:
                        semantic_end = start + boundary_pos + len(boundary)
                        break

                if semantic_end < end:
                    end = semantic_end
                else:

                    end = start + int(len(current_chunk) // 1.2)

                current_chunk = text[start:end]

            chunk = current_chunk.strip()
            if chunk:
                chunks.append(chunk)

            start = end

        return chunks
