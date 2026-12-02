"""Command-line interface for conversational memory."""

import argparse
import json
from pathlib import Path
from dotenv import load_dotenv
from .store import MemoryStore


def main():
    parser = argparse.ArgumentParser(prog="evinexus")
    parser.add_argument("--store", type=Path, default=Path(".evinexus"))
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build memory from a conversation JSON file")
    build.add_argument("name")
    build.add_argument("input", type=Path)
    ask = commands.add_parser("ask", help="Ask a question of a published memory")
    ask.add_argument("name")
    ask.add_argument("question")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env")
    store = MemoryStore(args.store, args.name)
    if args.command == "build":
        output = store.build(json.loads(args.input.read_text()))
    else:
        with store.reader() as reader:
            result = reader.answer_question(args.question)
            output = {
                "answer": result["answer"],
                "reason": result.get("reason"),
                "coverage": result.get("coverage"),
                "usage": reader.answer_generator.llm_client.config.usage_ledger.snapshot(),
            }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
