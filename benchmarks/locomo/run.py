"""Run the LoCoMo build, answer and judge stages through the public memory API."""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from evinexus.config import Config
from evinexus.infrastructure import LLMClient
from evinexus.store import MemoryStore, write_json
from dataset import conversation_from_locomo
from judge import evaluate_answer_with_llm_judge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--store", type=Path, default=Path(".evinexus"))
    parser.add_argument("--output", type=Path, default=Path("results/locomo.json"))
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    samples = json.loads(args.dataset.read_text())
    judge_config = Config.for_stage("judge", args.store)
    judge = LLMClient(judge_config)
    conversations = []
    correct = total = 0
    for index, sample in enumerate(samples):
        store = MemoryStore(args.store, f"locomo-{index}")
        build = store.build(conversation_from_locomo(sample))
        questions = []
        with store.reader() as reader:
            for item in sample["qa"]:
                if item["category"] == 5:
                    continue
                prediction = reader.answer_question(item["question"])
                grade = evaluate_answer_with_llm_judge(
                    item["question"],
                    str(item["answer"]),
                    prediction["answer"],
                    judge,
                    judge_config.llm_config.model,
                    raise_on_error=True,
                )
                correct += grade["score"]
                total += 1
                questions.append(
                    {
                        "category": item["category"],
                        "question": item["question"],
                        "gold": item["answer"],
                        "answer": prediction["answer"],
                        "evaluation": grade,
                    }
                )
            usage = reader.answer_generator.llm_client.config.usage_ledger.snapshot()
        conversations.append({"build": build, "answer_usage": usage, "questions": questions})
        write_json(
            args.output,
            {
                "complete": index + 1 == len(samples),
                "correct": correct,
                "total": total,
                "accuracy": correct / total if total else None,
                "judge_usage": judge_config.usage_ledger.snapshot(),
                "conversations": conversations,
            },
        )
    print(f"{correct}/{total}")


if __name__ == "__main__":
    main()
