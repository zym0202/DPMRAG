"""dpmrag: graph construction, question answering and evaluation."""
from build.dpmrag import DPMRAG
from config import DPMConfig
from evaluation.eval_base import evaluator
from pathlib import Path
from selfRef.query_analyze import SelfReflection
import argparse
import json
import os
import shutil
import yaml

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "build", "ask", "evaluate"])
    parser.add_argument("--config", default=str(ROOT / "config/EConfig.yaml"))
    parser.add_argument("--question")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N questions")
    args = parser.parse_args()
    if args.command == "ask" and not args.question:
        parser.error("ask requires --question")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    config_path = Path(args.config).resolve()
    runtime = ROOT / "runtime"
    runtime.mkdir(exist_ok=True)
    os.chdir(runtime)
    if args.command == "prepare":
        folder = ROOT / "runtime/wiki/input"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "data/wiki/2wikimultihopqa_corpus.json", folder)
        print(f"Wiki corpus prepared: {folder}")
        return
    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    folder = Path(raw["config"]["main_folder"])
    if not folder.is_absolute():
        folder = ROOT / folder
    folder.mkdir(parents=True, exist_ok=True)
    raw["config"]["main_folder"] = str(folder.resolve())
    raw["model_config"]["api_keys"] = os.getenv("OPENAI_API_KEY") or raw[
        "model_config"
    ].get("api_keys")
    if os.getenv("OPENAI_BASE_URL"):
        raw["model_config"]["base_url"] = os.environ["OPENAI_BASE_URL"]
    if os.getenv("EMBEDDING_MODEL"):
        raw["embedding_config"]["embedding_model_name"] = os.environ["EMBEDDING_MODEL"]
    config = DPMConfig(raw)
    if args.command == "build":
        if not list((folder / "input").glob("*.json")):
            parser.error(
                "No input corpus: run python run.py prepare first (or populate configured main_folder/input)"
            )
        DPMRAG(config, web_ui=True).run()
        return
    if not Path(config.graph_path).exists():
        parser.error("Graph missing: run python run.py build first")
    engine = SelfReflection(config)
    if args.command == "ask":
        answer, _ = engine.reflect_valid(args.question)
        print(answer)
        return
    with (ROOT / "data/wiki/2wikimultihopqa.json").open(encoding="utf-8") as stream:
        samples = json.load(stream)
    samples = samples[: args.limit]
    gold = []
    for sample in samples:
        answers = sample["answer"]
        answers = [answers] if isinstance(answers, str) else list(answers)
        gold.append(list(dict.fromkeys(answers + sample.get("answer_aliases", []))))
    evaluator([s["question"] for s in samples], gold, engine)


if __name__ == "__main__":
    main()
