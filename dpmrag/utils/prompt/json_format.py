from pydantic import BaseModel


class semantic_group(BaseModel):
    semantic_unit: str
    entities: list[str]
    relationships: list[str]


class text_decomposition(BaseModel):
    Output: list[semantic_group]


class relationship_reconstraction(BaseModel):
    source: str
    relationship: str
    target: str


class elements(BaseModel):
    title: str
    description: str


class decomposed_text(BaseModel):
    elements: list[str]


class query_pro(BaseModel):
    entities: list[str]
    key: list[str]
    paths: list[list[str]]


class path_scores(BaseModel):
    scores: list[float]


class question_rescore(BaseModel):
    questions: list[str]


class sence_reexplore(BaseModel):
    key: list[str]
