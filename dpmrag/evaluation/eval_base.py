from .qa_eval import QAAccuracy, QAExactMatch, QAF1Score
from tqdm import tqdm
import logging
import numpy as np
import re


def clean_answer(text):
    cleaned = re.sub(r"<think>|</think>|\n", "", text)
    return re.sub(r"\s+", " ", cleaned).strip().strip("'\",")


def evaluator(queries, gold_answers, search_tools):
    """Evaluate every question from index zero using QA metrics only."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler("./evaluation.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    for name in ["openai", "httpx", "httpcore"]:
        logging.getLogger(name).setLevel(logging.WARNING)
    answers = []
    for index, question in enumerate(tqdm(queries, desc="Processing queries")):
        answer, _ = search_tools.reflect_valid(question)
        answers.append(answer)
        logging.info("Processed query %s (index: %s)", index + 1, index)
        logging.info("Question: %s", question)
        logging.info("Model answer: %s", answer)
        if gold_answers is not None and index < len(gold_answers):
            logging.info("Gold answers: %s", gold_answers[index])
    if gold_answers is not None and answers:
        metrics = {}
        for metric in [QAExactMatch(), QAF1Score(), QAAccuracy()]:
            overall, _ = metric.calculate_metric_scores(
                gold_answers=gold_answers,
                predicted_answers=answers,
                aggregation_fn=np.max,
            )
            metrics.update(overall)
        metrics = {key: round(float(value), 4) for key, value in metrics.items()}
        print(f"Evaluation results for QA: {metrics}")
    return answers
