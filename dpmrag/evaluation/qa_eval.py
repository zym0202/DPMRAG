from collections import Counter
from typing import List, Dict, Tuple, Callable
import numpy as np
import re
import string


class QAExactMatch:
    metric_name: str = "qa_exact_match"

    def __init__(self):
        pass

    def calculate_metric_scores(
        self,
        gold_answers: List[List[str]],
        predicted_answers: List[str],
        aggregation_fn: Callable = np.max,
    ) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        Calculates the Exact Match (EM) score.

        Args:
            gold_answers (List[List[str]]): List of lists containing ground truth answers.
            predicted_answers (List[str]): List of predicted answers.
            aggregation_fn (Callable): Function to aggregate scores across multiple gold answers (default: np.max).

        Returns:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - A dictionary with the averaged EM score.
                - A list of dictionaries with EM scores for each example.
        """

        assert len(gold_answers) == len(
            predicted_answers
        ), "Length of gold answers and predicted answers should be the same."

        example_eval_results = []
        total_em = 0

        for gold_list, predicted in zip(gold_answers, predicted_answers):
            em_scores = [
                1.0 if normalize_answer(gold) == normalize_answer(predicted) else 0.0
                for gold in gold_list
            ]
            aggregated_em = aggregation_fn(em_scores)
            example_eval_results.append({"ExactMatch": aggregated_em})
            total_em += aggregated_em

        avg_em = total_em / len(gold_answers) if gold_answers else 0.0
        pooled_eval_results = {"ExactMatch": avg_em}

        return pooled_eval_results, example_eval_results


class QAF1Score:
    metric_name: str = "qa_f1_score"

    def __init__(self):
        pass

    def calculate_metric_scores(
        self,
        gold_answers: List[List[str]],
        predicted_answers: List[str],
        aggregation_fn: Callable = np.max,
    ) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        """
        Calculates the F1 score.

        Args:
            gold_answers (List[List[str]]): List of lists containing ground truth answers.
            predicted_answers (List[str]): List of predicted answers.
            aggregation_fn (Callable): Function to aggregate scores across multiple gold answers (default: np.max).

        Returns:
            Tuple[Dict[str, float], List[Dict[str, float]]]:
                - A dictionary with the averaged F1 score.
                - A list of dictionaries with F1 scores for each example.
        """
        assert len(gold_answers) == len(
            predicted_answers
        ), "Length of gold answers and predicted answers should be the same."

        def compute_f1(gold: str, predicted: str) -> float:
            gold_tokens = normalize_answer(gold).split()
            predicted_tokens = normalize_answer(predicted).split()
            common = Counter(predicted_tokens) & Counter(gold_tokens)
            num_same = sum(common.values())

            if num_same == 0:
                return 0.0

            precision = 1.0 * num_same / len(predicted_tokens)
            recall = 1.0 * num_same / len(gold_tokens)
            return 2 * (precision * recall) / (precision + recall)

        example_eval_results = []
        total_f1 = 0.0

        for gold_list, predicted in zip(gold_answers, predicted_answers):
            f1_scores = [compute_f1(gold, predicted) for gold in gold_list]
            aggregated_f1 = aggregation_fn(f1_scores)
            example_eval_results.append({"F1": aggregated_f1})
            total_f1 += aggregated_f1

        avg_f1 = total_f1 / len(gold_answers) if gold_answers else 0.0
        pooled_eval_results = {"F1": avg_f1}

        return pooled_eval_results, example_eval_results


class QAAccuracy:
    metric_name: str = "qa_accuracy"

    def __init__(self):
        pass

    def calculate_metric_scores(
        self,
        gold_answers: List[List[str]],
        predicted_answers: List[str],
        aggregation_fn: Callable = np.max,
    ) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        assert len(gold_answers) == len(predicted_answers)

        example_eval_results = []
        total_accuracy = 0.0
        total_correct = 0

        for i, (gold_list, predicted) in enumerate(
            zip(gold_answers, predicted_answers)
        ):

            is_correct = False
            for gold in gold_list:
                norm_gold = normalize_answer(gold)
                norm_pred = normalize_answer(predicted)

                if (
                    norm_gold == norm_pred
                    or norm_gold in norm_pred
                    or norm_pred in norm_gold
                ):
                    is_correct = True
                    break

            accuracy_score = 1.0 if is_correct else 0.0
            example_eval_results.append({"Accuracy": accuracy_score})
            total_accuracy += accuracy_score
            if is_correct:
                total_correct += 1

        avg_accuracy = total_accuracy / len(gold_answers) if gold_answers else 0.0
        pooled_eval_results = {
            "Accuracy": avg_accuracy,
            "CorrectCount": total_correct,
            "TotalCount": len(gold_answers),
        }

        return pooled_eval_results, example_eval_results


def normalize_answer(answer: str) -> str:
    """
    Normalize a given string by applying the following transformations:
    1. Convert the string to lowercase.
    2. Remove punctuation characters.
    3. Remove the articles "a", "an", and "the".
    4. Normalize whitespace by collapsing multiple spaces into one.

    Args:
        answer (str): The input string to be normalized.

    Returns:
        str: The normalized string.
    """

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    def remove_trailing_punctuation(text):

        return text.rstrip(string.punctuation + " ")

    result = white_space_fix(remove_articles(remove_punc(lower(answer))))
    return remove_trailing_punctuation(result)
