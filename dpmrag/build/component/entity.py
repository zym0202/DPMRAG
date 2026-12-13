from .unit import Unit_base
from storage import genid
from typing import List, Union
from utils.readable_index import entity_index

entity_index_counter = entity_index()


class Entity(Unit_base):
    def __init__(self, raw_context: str, text_hash_id: Union[str, List[str]] = None):
        self.raw_context = raw_context
        if text_hash_id is None:
            self.text_hash_id = []
        elif isinstance(text_hash_id, str):
            self.text_hash_id = [text_hash_id]
        else:
            self.text_hash_id = text_hash_id

        self._hash_id = None
        self._human_readable_id = None

    @property
    def hash_id(self):
        if not self._hash_id:
            self._hash_id = genid([self.raw_context], "sha256")
        return self._hash_id

    @property
    def human_readable_id(self):
        if not self._human_readable_id:
            self._human_readable_id = entity_index_counter.increment()
        return self._human_readable_id
