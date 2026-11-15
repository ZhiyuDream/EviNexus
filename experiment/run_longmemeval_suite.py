"""Run the four requested LME batches, temporal first, with durable status.

Each batch delegates to run_longmemeval.py. Reuse --out-dir to resume.
"""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiment.run_longmemeval import (DEFAULT_DATASET, DEFAULT_TYPES, atomic_json,
    positive_int, summarize, make_config, checkpoint_signature, DEFAULT_FRAGMENT_MAX_LENGTH)


def seed_combined(directory, args):
    """Reuse earlier per-type answers; the runner revalidates build manifests."""
    target = directory / "all_results.json"
    if target.exists():
        return
    previous, elapsed = {}, 0
    settings = {"api_attempts": 6, "api_timeout": 180,
                "fragment_max_length": int(os.getenv("FRAGMENT_MAX_LENGTH", str(DEFAULT_FRAGMENT_MAX_LENGTH)))}
    for question_type in DEFAULT_TYPES:
        source = directory / f"{question_type}.json"
        if not source.exists():
            continue
        result = json.loads(source.read_text())
        if (result["model"] != args.model or result["judge_model"] != args.judge_model or
                result["settings"]["fragment_max_length"] != settings["fragment_max_length"]):
            raise ValueError("Earlier batch model / fragment window differs")
        previous.update({row["question_id"]: row for row in result["results"]})
        elapsed += result.get("elapsed_seconds", 0)
    if previous:
        data = json.loads(Path(args.dataset).read_text())
        samples = [sample for sample in data if sample["question_type"] in DEFAULT_TYPES]
        config = make_config(args.model, settings)
        atomic_json(target, {"run_signature": checkpoint_signature(samples, config, args.judge_model),
                            "elapsed_seconds": elapsed, "results": list(previous.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--parallel", type=positive_int, default=50)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--qa-model", help="override only the QA model")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--api-attempts", type=positive_int, default=6)
    parser.add_argument("--api-timeout", type=float, default=180)
    parser.add_argument("--all-at-once", action="store_true",
                        help="queue all four types together; reuse earlier per-type results")
    parser.add_argument("--reuse-completed-from", help="pass a snapshot to migrate completed builds to new settings")
    parser.add_argument("--after-results", nargs="+", help="wait for these result/status JSON files to finish before starting")
    args = parser.parse_args()
    directory = Path(args.out_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "suite.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another suite is using --out-dir")
    state = {"status": "running", "pid": os.getpid(), "parallel": args.parallel,
             "types": DEFAULT_TYPES, "started_at": datetime.now().isoformat(), "batches": {},
             "build_model": args.model, "qa_model": args.qa_model or args.model,
             "judge_model": args.judge_model, "skip_build": args.skip_build}
    child = None

    def save():
        state["updated_at"] = datetime.now().isoformat()
        atomic_json(directory / "suite_status.json", state)

    def stop(signum, frame):
        if child and child.poll() is None:
            child.send_signal(signum)
        state["status"] = "interrupted"
        save()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()
    if args.after_results:
        state["status"] = "waiting"
        while True:
            dependencies = []
            for name in args.after_results:
                try:
                    dependency = json.loads(Path(name).read_text())
                    status = dependency.get("status", "unknown")
                except (OSError, ValueError):
                    status = "not_ready"
                dependencies.append({"path": name, "status": status})
            if state.get("dependencies") != dependencies:
                state["dependencies"] = dependencies
                save()
                print(f"Waiting for dependencies: {dependencies}", flush=True)
            if all(dependency["status"] in ("complete", "complete_with_errors") for dependency in dependencies):
                break
            time.sleep(15)
        if args.reuse_completed_from:
            snapshot = directory / "reuse_input_snapshot.json"
            atomic_json(snapshot, json.loads(Path(args.reuse_completed_from).read_text()))
            args.reuse_completed_from = str(snapshot)
        state["status"] = "running"
        save()
    failed_batches = []
    if args.all_at_once:
        seed_combined(directory, args)
    batches = [("all", DEFAULT_TYPES)] if args.all_at_once else [(kind, [kind]) for kind in DEFAULT_TYPES]
    for question_type, selected_types in batches:
        result_path = directory / ("all_results.json" if args.all_at_once else f"{question_type}.json")
        log_path = directory / f"{question_type}.log"
        state["current_type"] = question_type
        state["batches"][question_type] = {"status": "running", "result": str(result_path), "log": str(log_path)}
        save()
        command = [sys.executable, "-u", str(Path(__file__).with_name("run_longmemeval.py")),
                   "--dataset", args.dataset, "--types", *selected_types,
                   "--model", args.model, "--judge-model", args.judge_model,
                   "--build-parallel", str(args.parallel), "--qa-parallel", str(args.parallel),
                   "--judge-parallel", str(args.parallel), "--out", str(result_path)]
        command.extend(["--api-attempts", str(args.api_attempts), "--api-timeout", str(args.api_timeout)])
        if args.reuse_completed_from:
            command.extend(["--reuse-completed-from", args.reuse_completed_from])
        if args.qa_model:
            command.extend(["--qa-model", args.qa_model])
        if args.skip_build:
            command.append("--skip-build")
        print(f"Starting {question_type}; result={result_path}", flush=True)
        with log_path.open("a", buffering=1) as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            state["child_pid"] = child.pid
            save()
            try:
                code = child.wait()
            except SystemExit:
                # Wait outside the signal handler: reentrant Popen.wait()
                # deadlocks on the waitpid lock held by the interrupted wait.
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                raise
        state.pop("child_pid", None)
        batch = state["batches"][question_type]
        batch.update(status="complete" if code == 0 else "failed", exit_code=code)
        if result_path.exists():
            result = json.loads(result_path.read_text())
            batch["summary"] = result["summary"]
            if question_type == "temporal-reasoning" or args.all_at_once:
                state["temporal_acceptance"] = result["temporal_acceptance"]
        save()
        print(f"Finished {question_type}: {batch}", flush=True)
        if code:
            failed_batches.append(question_type)
            # The batch records failed questions alongside successful scores.
            # A question error must not prevent the other requested types.
            if not result_path.exists() or result.get("status") != "failed":
                state["status"] = "failed"
                save()
                return code
    combined = []
    final_status = "complete_with_errors" if failed_batches else "complete"
    if not args.all_at_once:
        for question_type in DEFAULT_TYPES:
            combined.extend(json.loads((directory / f"{question_type}.json").read_text())["results"])
        summary = summarize({result["question_id"]: result for result in combined})
        atomic_json(directory / "all_results.json", {"status": final_status, "total": len(combined),
            "summary": summary, "temporal_acceptance": state.get("temporal_acceptance"), "results": combined})
    state["status"] = final_status
    state["failed_batches"] = failed_batches
    state.pop("current_type", None)
    save()
    lock.close()
    return 1 if failed_batches else 0


if __name__ == "__main__":
    sys.exit(main())
