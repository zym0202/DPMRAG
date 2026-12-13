from .answer import answer_prompt, answer_prompt_Chinese
from .decompose import decompos_query, decompos_query_Chinese
from .json_format import (
    text_decomposition,
    relationship_reconstraction,
    decomposed_text,
    query_pro,
    path_scores,
    question_rescore,
    sence_reexplore,
)
from .path_score import single_path_score_prompt, single_path_score_prompt_Chinese
from .query_process import query_build_path_prompt, query_build_path_prompt_Chinese
from .relationship_reconstraction import (
    relationship_reconstraction_prompt,
    relationship_reconstraction_prompt_Chinese,
)
from .text_decomposition import (
    text_decomposition_prompt,
    text_decomposition_prompt_Chinese,
)
from .translation import translate_prompt
from LLM.LLM_state import get_api_client
from selfRef.question_score import query_score_prompt, query_score_prompt_Chinese
from selfRef.re_explore import sence_explore_prompt, sence_explore_prompt_Chinese


class prompt_manager:
    def __init__(self, language: str):
        self.language = language

    @property
    def text_decomposition(self):
        match self.language:
            case "English":
                return text_decomposition_prompt
            case "Chinese":
                return text_decomposition_prompt_Chinese
            case _:
                return self.translate(text_decomposition_prompt)

    @property
    def relationship_reconstraction(self):
        match self.language:
            case "English":
                return relationship_reconstraction_prompt
            case "Chinese":
                return relationship_reconstraction_prompt_Chinese
            case _:
                return self.translate(relationship_reconstraction_prompt)

    @property
    def decompose_query(self):
        match self.language:
            case "English":
                return decompos_query
            case "Chinese":
                return decompos_query_Chinese
            case _:
                return self.translate(decompos_query)

    @property
    def answer(self):
        match self.language:
            case "English":
                return answer_prompt
            case "Chinese":
                return answer_prompt_Chinese
            case _:
                return self.translate(answer_prompt)

    def translate(self, prompt: str):
        prompt = translate_prompt.format(language=self.language, prompt=prompt)
        input_dict = {"query": prompt}
        response = get_api_client().request(input_dict)
        return response

    @property
    def text_decomposition_json(self):
        return text_decomposition

    @property
    def relationship_reconstraction_json(self):
        return relationship_reconstraction

    @property
    def decomposed_text_json(self):
        return decomposed_text

    @property
    def query_analysis(self):
        match self.language:
            case "English":
                return query_build_path_prompt
            case "Chinese":
                return query_build_path_prompt_Chinese
            case _:
                return self.translate(query_build_path_prompt)

    @property
    def query_pro_json(self):
        return query_pro

    @property
    def path_select_score(self):
        match self.language:
            case "English":
                return single_path_score_prompt
            case "Chinese":
                return single_path_score_prompt_Chinese
            case _:
                return self.translate(single_path_score_prompt)

    @property
    def path_select_score_json(self):
        return path_scores

    @property
    def question_score(self):
        match self.language:
            case "English":
                return query_score_prompt
            case "Chinese":
                return query_score_prompt_Chinese
            case _:
                return self.translate(query_score_prompt)

    @property
    def question_rescore_json(self):
        return question_rescore

    @property
    def sence_explore(self):
        match self.language:
            case "English":
                return sence_explore_prompt
            case "Chinese":
                return sence_explore_prompt_Chinese
            case _:
                return self.translate(sence_explore_prompt)

    @property
    def sence_reexplore_json(self):
        return sence_reexplore
