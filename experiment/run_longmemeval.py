"""LongMemEval: spawned build workers and independent QA / judge thread pools.

Completed namespaces have a fingerprinted manifest. Results are checkpointed
atomically after each stage; use the same --out to resume QA and judge as well.
"""

import os
# Override inherited values, before any native library is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.setdefault("TMPDIR", "/data/users/zzy/.tmp")

import argparse
import contextlib
import fcntl
import hashlib
import json
import multiprocessing
import re
import shutil
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

project_root = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, project_root)
sys.path.insert(0, str(Path(project_root) / "experiment"))

from config import Config

DEFAULT_DATASET = "/data/users/zzy/RUC/datasets/longmemeval/longmemeval_s"
DEFAULT_TYPES = ["temporal-reasoning", "multi-session", "knowledge-update", "single-session-preference"]
CACHE_FILES = ("cache.json", "embeddings.npy", "faiss_index.bin", "content_hash_map.json")
BUILD_VERSION = 3
DEFAULT_FRAGMENT_MAX_LENGTH = 25000
QA_OPTION_DEFAULTS = {
    'QA_FRAGMENT_VIEW': 'prefix', 'QA_DECISION_GATE': 'false', 'QA_COMPLETE_ANSWER': 'false',
    'QA_SHORT_ANSWER_OK': 'false', 'QA_EVIDENCE_COVERAGE': 'false', 'QA_EVIDENCE_STOP': 'false',
    'QA_GAP_FRAGMENT_FALLBACK': 'false', 'QA_TIME_GROUNDING': 'false',
    'QA_FRAGMENT_SOURCE_TIME': 'false', 'QA_SOURCE_IDS': 'false',
    'QA_INCLUDE_SEED_FRAGMENTS': 'false',
    'QA_AUTO_SOURCE_FRAGMENTS': 'false',
    'QA_EXPANDED_FRAGMENT_TOP_K': '0',
    'QA_REPAIR_RETRIEVAL_PLAN': 'true',
    'QA_GRAPH_EXPANSION_DEPTH': '2',
    'QA_GRAPH_EXPANSION_LIMIT': '50',
    'QA_EXPANDED_NODE_TOKEN_BUDGET': '0',
    'QA_FRAGMENT_MAX_FRAGMENTS': '12',
    'QA_FRAGMENT_RANKER': 'weighted_terms',
    'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'false', 'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'false',
    'QA_MAX_LAYER': '0', 'QA_LAYER0_TOP_K': '2', 'QA_LAYER2_TOP_K': '20',
    'QA_INITIAL_RECALL_SCALE': '1',
    'QA_DISABLE_FRAGMENTS': 'false', 'QA_DISABLE_EXPANSION': 'false',
    'QA_FUSED_ANSWER_DECISION': 'false',
    'QA_RERANK_EXPANDED': 'false', 'QA_DISABLE_SEMANTIC_CANDIDATES': 'false',
}


def qa_options():
    options = {key: os.getenv(key, default).lower() for key, default in QA_OPTION_DEFAULTS.items()
               if os.getenv(key, default).lower() != default}
    # Always stamp this policy: historical outputs without the key used sources.
    options['QA_AUTO_SOURCE_FRAGMENTS'] = os.getenv('QA_AUTO_SOURCE_FRAGMENTS', 'false').lower()
    options['QA_EXPANDED_FRAGMENT_TOP_K'] = os.getenv('QA_EXPANDED_FRAGMENT_TOP_K', '0').lower()
    options['QA_REPAIR_RETRIEVAL_PLAN'] = os.getenv('QA_REPAIR_RETRIEVAL_PLAN', 'true').lower()
    return options


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def make_config(model, settings):
    config = Config()
    config.set_llm_model(model)
    config.max_retries = settings["api_attempts"]
    config.api_timeout = settings["api_timeout"]
    config.strict_api_errors = True
    config.fragment_max_length = settings["fragment_max_length"]
    config.llm_split_on_session_change = settings.get("session_boundary_llm", True)
    config.content_filter_retries = settings.get("content_filter_retries", 3)
    config.lme_build_version = settings.get("build_version", BUILD_VERSION)
    config.accepted_build_fingerprints = settings.get("accepted_build_fingerprints", {})
    if settings.get('cache_dir'):
        config.cache_dir = settings['cache_dir']
    if settings.get('neo4j_uri'):
        config.neo4j_uri = settings['neo4j_uri']
    return config


def connect_neo4j(config):
    from core.infrastructure.neo4j_client import Neo4jClient
    client = Neo4jClient(uri=config.neo4j_uri, username=config.neo4j_username,
                         password=config.neo4j_password, database=config.neo4j_database)
    if not client.connect():
        client.close()
        raise RuntimeError("Neo4j connection failed")
    return client


def namespace_for(sample):
    qid = str(sample["question_id"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", qid):
        raise ValueError(f"Unsafe question_id: {qid!r}")
    return f"lme_{qid}"


def fingerprint(sample, config):
    version = getattr(config, "lme_build_version", BUILD_VERSION)
    identity = {"version": version, "sample": sample,
                "model": config.llm_model, "embedding_model": config.embedding_model,
                "fragment_max_length": config.fragment_max_length,
                "neo4j_uri": config.neo4j_uri, "neo4j_database": config.neo4j_database}
    if version >= 3:
        identity["session_boundary_llm"] = config.llm_split_on_session_change
        identity["content_filter_retries"] = config.content_filter_retries
    return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def checkpoint_signature(samples, config, judge_model, qa_model=None):
    identity = {
        "builds": [fingerprint(sample, config) for sample in samples],
        "judge_model": judge_model}
    accepted = getattr(config, "accepted_build_fingerprints", {})
    if accepted:
        identity["accepted_build_fingerprints"] = accepted
    if qa_model and qa_model != config.llm_model:
        identity["qa_model"] = qa_model
    if qa_options():
        identity['qa_options'] = qa_options()
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def graph_counts(client, namespace):
    rows = client.execute_read(
        "MATCH (n) WHERE n.namespace=$ns RETURN count(n) AS nodes, "
        "sum(CASE WHEN n.layer=0 THEN 1 ELSE 0 END) AS fragments", {"ns": namespace})
    return rows[0] if rows else {"nodes": 0, "fragments": 0}


def completed_build(sample, config, client, graph_count_snapshot=None):
    namespace = namespace_for(sample)
    directory = Path(config.cache_dir) / namespace
    try:
        manifest = json.loads((directory / "lme_complete.json").read_text())
        accepted = getattr(config, "accepted_build_fingerprints", {}).get(sample["question_id"])
        if manifest["fingerprint"] not in (fingerprint(sample, config), accepted):
            return None
        if any((directory / name).stat().st_size != manifest["files"][name] for name in CACHE_FILES):
            return None
    except (OSError, ValueError, KeyError):
        return None
    # Connection errors must propagate, not trigger a destructive rebuild.
    counts = (graph_counts(client, namespace) if graph_count_snapshot is None
              else graph_count_snapshot.get(namespace, {'nodes': 0, 'fragments': 0}))
    if counts != manifest["graph_counts"] or not counts["fragments"]:
        return None
    return manifest


def close_api(*clients):
    for client in clients:
        if client is None:
            continue
        handles = getattr(client, "clients", {}).values() if hasattr(client, "clients") else [getattr(client, "client", None)]
        for handle in handles:
            if handle is not None:
                handle.close()


def native_single_thread():
    import faiss
    # OpenMP settings are per calling thread on some builds.
    faiss.omp_set_num_threads(1)


def convert_time(lme_time: str) -> str:
    """'2023/05/20 (Sat) 02:21' -> '20 May 2023 02:21'"""
    try:
        dt = datetime.strptime(lme_time.strip(), "%Y/%m/%d (%a) %H:%M")
        return f"{dt.day} {dt.strftime('%B')} {dt.year} {dt.strftime('%H:%M')}"
    except Exception:
        return lme_time


def sample_to_messages(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
    """LongMemEval sample -> HAmem messages 格式"""
    sessions = sample.get("haystack_sessions", [])
    dates = sample.get("haystack_dates", [])
    messages = []
    for si, session_msgs in enumerate(sessions):
        session_time = convert_time(dates[si]) if si < len(dates) else "unknown"
        for turn in session_msgs:
            role = turn.get("role", "user")
            if role not in ("user", "assistant"):
                continue
            messages.append({
                "role": role,
                "content": turn.get("content", ""),
                "speaker": "User" if role == "user" else "Assistant",
                "session": f"session_{si}",
                "session_time": session_time,
                "timestamp": session_time,
                "metadata": {"session": f"session_{si}", "session_time": session_time},
            })
    return messages


def build_one(sample, model, settings, log_dir):
    """One isolated process, one namespace lock and one log per build."""
    namespace = namespace_for(sample)
    config = make_config(model, settings)
    config.content_filter_fallback = True
    state_dir = Path(config.cache_dir) / ".lme_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    out = {"question_id": sample["question_id"], "namespace": namespace}
    log_path = Path(log_dir) / f"build_{sample['question_id']}.log"
    out["build_log"] = str(log_path.resolve())
    builder = client = None
    with (state_dir / f"{namespace}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {**out, "build_ok": False, "build_error": "Namespace is locked by another build"}
        with log_path.open("a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                native_single_thread()
                client = connect_neo4j(config)
                manifest = completed_build(sample, config, client)
                if manifest:
                    return {**manifest["result"], **out, "skipped_build": True}
                # Only this selected namespace is reset, after obtaining its lock.
                client.execute_write("MATCH (n) WHERE n.namespace=$ns DETACH DELETE n", {"ns": namespace})
                directory = Path(config.cache_dir) / namespace
                if directory.exists():
                    shutil.rmtree(directory)
                from core.memory import MemoryBuilder, ConversationData
                from core.infrastructure.token_tracker import TokenTracker
                tracker = TokenTracker()
                builder = MemoryBuilder(config)
                started = time.monotonic()
                result = builder.build_memory(
                    ConversationData.from_dict({"messages": sample_to_messages(sample), "metadata": {}}),
                    namespace=namespace, token_tracker=tracker, llm_provider=config.llm_provider)
                builder._check_api_failures()
                cache = builder.cache
                counts = graph_counts(client, namespace)
                if counts["fragments"] != result.total_fragments or counts["nodes"] != len(cache.cache["nodes"]):
                    raise RuntimeError(f"Incomplete graph: {counts}, cache nodes={len(cache.cache['nodes'])}, fragments={result.total_fragments}")
                if not cache.faiss_index or cache.faiss_index.ntotal != len(cache.embeddings):
                    raise RuntimeError("Incomplete FAISS index")
                out.update(build_ok=True, build_time=round(time.monotonic() - started, 1),
                           build_tokens=tracker.get_total_tokens(), build_stats=result.to_dict(),
                           build_api={"llm": builder.llm_client.request_stats.snapshot(),
                                      "embedding": builder.embedding_manager.request_stats.snapshot()})
                out["build_config"] = {key: settings.get(key) for key in
                                       ("build_version", "fragment_max_length", "session_boundary_llm")}
                details = builder.llm_client.request_stats.failure_details()
                out["build_content_filter_warnings"] = builder.content_filter_warnings
                out["build_api_errors"] = details
                out["build_degraded"] = any(detail["code"] == "content_filter" for detail in details)
                files = {name: (directory / name).stat().st_size for name in CACHE_FILES}
                atomic_json(directory / "lme_complete.json", {
                    "fingerprint": fingerprint(sample, config), "graph_counts": counts,
                    "files": files, "result": out, "completed_at": datetime.now().isoformat()})
                return out
            except Exception as error:
                import traceback
                traceback.print_exc()
                if builder:
                    details = [detail for api in (builder.llm_client, builder.embedding_manager)
                               for detail in api.request_stats.failure_details()]
                    out["build_api_errors"] = details
                    if any(detail["code"] == "content_filter" for detail in details):
                        out["build_error_kind"] = "content_filter"
                    elif any(detail["code"] == "context_length_exceeded" for detail in details):
                        out["build_error_kind"] = "context_length_exceeded"
                return {**out, "build_ok": False, "build_error": f"{type(error).__name__}: {error}"}
            finally:
                if client:
                    client.close()
                if builder:
                    if getattr(builder, "_neo4j_client", None):
                        builder._neo4j_client.close()
                    close_api(builder.llm_client, builder.embedding_manager)


def qa_one(sample, model, settings, qa_factory=None):
    from core.infrastructure import UnifiedCache, EmbeddingManager, LLMClient, UsageLedger
    from core.search.qa_system import QASystem
    native_single_thread()
    config = make_config(model, settings)
    config.usage_ledger = UsageLedger()
    build_config = make_config(settings.get("build_model", model), settings)
    namespace = namespace_for(sample)
    out = {"question_id": sample["question_id"], "qa_model": model}
    client = llm = embedding = None
    started = time.monotonic()
    try:
        client = connect_neo4j(config)
        if not completed_build(sample, build_config, client, settings.get('graph_count_snapshot')):
            raise RuntimeError("No validated completion manifest; build this question first")
        llm = LLMClient(config)
        embedding = EmbeddingManager(config)
        cache = UnifiedCache(config.cache_dir, namespace, embedding)
        if cache.faiss_index is None or cache.faiss_index.ntotal != len(cache.embeddings) or not cache.embeddings:
            raise RuntimeError("Invalid or empty FAISS cache")
        initial_memory_vectors = cache.faiss_index.ntotal
        from collections import Counter
        source_layers = dict(Counter(str(n.get('layer', 0)) for n in cache.cache['nodes'].values()))
        max_layer = int(os.getenv('QA_MAX_LAYER', '0'))
        disable_fragments = os.getenv('QA_DISABLE_FRAGMENTS', 'false').lower() == 'true'
        disable_support = os.getenv('QA_DISABLE_ABSTRACTION_SUPPORT_EDGES', 'false').lower() == 'true'
        view = (cache.configure_qa_ablation(disable_support_edges=disable_support,
                    max_layer=max_layer, disable_fragments=disable_fragments)
                if max_layer or disable_fragments or disable_support
                else {'removed_nodes': 0, 'removed_edges': 0})
        out['qa_graph_view'] = {**view, 'source_nodes_by_layer': source_layers,
            'visible_nodes_by_layer': dict(Counter(str(n.get('layer', 0)) for n in cache.cache['nodes'].values())),
            'max_layer': max_layer, 'disable_fragments': disable_fragments}
        factory = qa_factory or QASystem
        qa = factory(cache=cache, storage=None, llm_client=llm, namespace=namespace,
                      max_hops=2, use_hybrid_search=True, neo4j_client=client,
                      default_provider=config.llm_provider)
        result = qa.answer_question(sample["question"])
        if cache.faiss_index.ntotal != initial_memory_vectors:
            raise RuntimeError('QA changed the memory FAISS index')
        failures = llm.request_stats.snapshot()["failures"] + embedding.request_stats.snapshot()["failures"]
        if failures:
            raise RuntimeError(f"QA has {failures} exhausted API calls")
        answer = result.get("answer", "")
        if not answer.strip():
            raise RuntimeError("QA returned an empty answer")
        out.update(qa_ok=True, answer=answer, reason=result.get("reason", ""),
                   stats=result.get("stats", {}), qa_time=round(time.monotonic() - started, 1),
                   qa_api={"llm": llm.request_stats.snapshot(), "embedding": embedding.request_stats.snapshot()},
                   usage_stats=config.usage_ledger.snapshot(),
                   query_index_stats={'initial_memory_vectors': initial_memory_vectors,
                       'final_memory_vectors': cache.faiss_index.ntotal,
                       'memoized_queries': len(cache._query_embedding_cache)},
                   **{key: result[key] for key in ('coverage', 'retrieval') if key in result})
    except Exception as error:
        out.update(qa_ok=False, qa_error=f"{type(error).__name__}: {error}")
    finally:
        if client:
            client.close()
        close_api(llm, embedding)
    return out


def judge_one(sample, answer, model, settings):
    from core.infrastructure import LLMClient, UsageLedger
    from experiment.llm_judge import evaluate_answer_with_llm_judge
    config = make_config(model, settings)
    config.usage_ledger = UsageLedger()
    llm = None
    started = time.monotonic()
    try:
        llm = LLMClient(config)
        evaluation = evaluate_answer_with_llm_judge(
            sample["question"], str(sample.get("answer", "")), answer, llm,
            model=settings["judge_model"], raise_on_error=True)
        return {"question_id": sample["question_id"], "judge_ok": True,
                "evaluation": evaluation, "judge_time": round(time.monotonic() - started, 1),
                "judge_api": llm.request_stats.snapshot(), "judge_usage_stats": config.usage_ledger.snapshot()}
    except Exception as error:
        return {"question_id": sample["question_id"], "judge_ok": False,
                "judge_error": f"{type(error).__name__}: {error}"}
    finally:
        close_api(llm)


def run_qa_judge(samples, results, args, settings, checkpoint, qa_worker=None):
    """QA completions feed a separate judge pool while remaining QA continues."""
    qa_pool = ThreadPoolExecutor(max_workers=args.qa_parallel, thread_name_prefix="lme_qa")
    judge_pool = ThreadPoolExecutor(max_workers=args.judge_parallel, thread_name_prefix="lme_judge")
    pending = {}
    qa_worker = qa_worker or qa_one
    try:
        for sample in samples:
            result = results[sample["question_id"]]
            if not result.get("build_ok"):
                continue
            if result.get("qa_ok"):
                if not args.skip_judge and not result.get("judge_ok"):
                    pending[judge_pool.submit(judge_one, sample, result["answer"], args.model, settings)] = ("judge", sample)
            else:
                qa_model = getattr(args, "qa_model", None) or args.model
                pending[qa_pool.submit(qa_worker, sample, qa_model, settings)] = ("qa", sample)
        done = {"qa": 0, "judge": 0}
        while pending:
            ready, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not ready:
                print(f"QA / Judge still running: {len(pending)} pending", flush=True)
            for future in ready:
                stage, sample = pending.pop(future)
                qid = sample["question_id"]
                try:
                    update = future.result()
                except Exception as error:
                    update = {f"{stage}_ok": False, f"{stage}_error": str(error)}
                results[qid].update(update)
                if update.get(f"{stage}_ok"):
                    results[qid].pop(f"{stage}_error", None)
                checkpoint()
                done[stage] += 1
                print(f"{stage} [{done[stage]}] {qid}: {update.get('evaluation', {}).get('label', update.get(stage + '_ok'))}", flush=True)
                if stage == "qa" and update.get("qa_ok") and not args.skip_judge:
                    pending[judge_pool.submit(judge_one, sample, update["answer"], args.model, settings)] = ("judge", sample)
    finally:
        qa_pool.shutdown(wait=True, cancel_futures=True)
        judge_pool.shutdown(wait=True, cancel_futures=True)


def summarize(results):
    by_type = {}
    for result in results.values():
        counts = by_type.setdefault(result["question_type"], {"total": 0, "scored": 0, "correct": 0, "errors": 0})
        counts["total"] += 1
        if result.get("judge_ok"):
            counts["scored"] += 1
            counts["correct"] += result["evaluation"]["label"] == "CORRECT"
        if any(result.get(key) is False for key in ("build_ok", "qa_ok", "judge_ok")):
            counts["errors"] += 1
    for counts in by_type.values():
        counts["accuracy"] = counts["correct"] / counts["total"]
        counts["scored_accuracy"] = counts["correct"] / counts["scored"] if counts["scored"] else None
    return by_type


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", "-d", default=DEFAULT_DATASET)
    parser.add_argument("--types", nargs="+", default=DEFAULT_TYPES)
    parser.add_argument("--indices", "-i", type=int, nargs="+")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", "-l", type=positive_int)
    parser.add_argument("--model", "-m", default="gpt-4.1-mini")
    parser.add_argument("--qa-model", help="override QA model while retaining the build model")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--build-parallel", type=positive_int, default=50)
    parser.add_argument("--qa-parallel", type=positive_int, default=50)
    parser.add_argument("--judge-parallel", type=positive_int, default=50)
    parser.add_argument("--api-attempts", type=positive_int, default=6)
    parser.add_argument("--api-timeout", type=float, default=180)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-qa", action="store_true", help="build only; skip QA and judge")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--out", help="checkpoint file; reuse this path to resume")
    parser.add_argument("--reuse-completed-from", help="snapshot to reuse validated completed builds across a build-setting change")
    args = parser.parse_args()
    if args.api_timeout <= 0:
        parser.error("--api-timeout must be positive")
    settings = {"api_attempts": args.api_attempts, "api_timeout": args.api_timeout,
                "fragment_max_length": int(os.getenv("FRAGMENT_MAX_LENGTH", str(DEFAULT_FRAGMENT_MAX_LENGTH))),
                "judge_model": args.judge_model, "build_version": BUILD_VERSION,
                "session_boundary_llm": True, "content_filter_retries": 3,
                "build_model": args.model, "qa_model": args.qa_model or args.model}
    if qa_options():
        settings['qa_options'] = qa_options()
    if settings["fragment_max_length"] < 1:
        parser.error("FRAGMENT_MAX_LENGTH must be positive")
    with open(args.dataset, encoding="utf-8") as handle:
        data = json.load(handle)
    if args.indices is not None:
        if any(i < 0 or i >= len(data) for i in args.indices):
            parser.error("--indices contains out-of-range index")
        indices = list(dict.fromkeys(args.indices))
    else:
        indices = [i for i, sample in enumerate(data) if i >= args.start and sample["question_type"] in args.types]
    if args.limit:
        indices = indices[:args.limit]
    samples = [data[i] for i in indices]
    if not samples:
        parser.error("no questions selected")
    if len({sample["question_id"] for sample in samples}) != len(samples):
        parser.error("duplicate question_id")
    for sample in samples:
        namespace_for(sample)
    config = make_config(args.model, settings)
    reuse_source = None
    if args.reuse_completed_from:
        reuse_source = json.loads(Path(args.reuse_completed_from).read_text())
        if reuse_source["model"] != args.model or reuse_source["judge_model"] != args.judge_model:
            parser.error("reuse snapshot models differ")
        previous_settings = dict(reuse_source["settings"])
        previous_settings.setdefault("build_version", 2)
        previous_settings.setdefault("session_boundary_llm", False)
        previous_settings.setdefault("content_filter_retries", 0)
        previous_config = make_config(args.model, previous_settings)
        previous_config.accepted_build_fingerprints = previous_settings.get("accepted_build_fingerprints", {})
        prior_results = {row["question_id"]: row for row in reuse_source["results"]}
        accepted = {}
        client = connect_neo4j(config)
        try:
            for sample in samples:
                if prior_results.get(sample["question_id"], {}).get("build_ok"):
                    manifest = completed_build(sample, previous_config, client)
                    if manifest:
                        accepted[sample["question_id"]] = manifest["fingerprint"]
        finally:
            client.close()
        settings["accepted_build_fingerprints"] = accepted
        config.accepted_build_fingerprints = accepted
    run_signature = checkpoint_signature(samples, config, args.judge_model, args.qa_model)
    output = Path(args.out or str(Path(project_root) / "experiment/results" / f"lme_eval_{int(time.time())}.json")).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    log_dir = output.parent / (output.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    # Prevent two controllers overwriting the same checkpoint.
    run_lock = output.with_suffix(output.suffix + ".lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another process is using --out")
    results = {sample["question_id"]: {"question_id": sample["question_id"],
               "question_type": sample["question_type"], "question": sample["question"],
               "expected_answer": sample.get("answer")} for sample in samples}
    previous_elapsed = 0
    if output.exists():
        old = json.loads(output.read_text())
        if old.get("run_signature") != run_signature and (
                not reuse_source or old.get("run_signature") != reuse_source.get("run_signature")):
            parser.error("checkpoint does not match dataset / models / build settings; choose another --out")
        for result in old["results"]:
            if old.get("qa_model", old.get("model")) != (args.qa_model or args.model):
                result = {key: value for key, value in result.items() if key not in
                    ("qa_ok", "judge_ok", "answer", "evaluation", "reason", "stats", "qa_time", "judge_time",
                     "qa_api", "judge_api", "qa_error", "judge_error", "qa_model", "usage_stats",
                     "judge_usage_stats", "query_index_stats", "coverage", "retrieval")}
            results[result["question_id"]].update(result)
        previous_elapsed = old.get("elapsed_seconds", 0)
    started = time.monotonic()

    def checkpoint(status="running"):
        summary = summarize(results)
        temporal = summary.get("temporal-reasoning")
        acceptance = None
        if temporal:
            acceptance = temporal["total"] == 133 and temporal["scored"] == 133 and temporal["accuracy"] >= 0.601
        atomic_json(output, {"run_signature": run_signature, "status": status,
            "model": args.model, "judge_model": args.judge_model, "types": args.types,
            "qa_model": args.qa_model or args.model,
            "parallel": {"build": args.build_parallel, "qa": args.qa_parallel, "judge": args.judge_parallel},
            "settings": settings, "total": len(samples), "summary": summary,
            "scored": sum(c["scored"] for c in summary.values()),
            "correct": sum(c["correct"] for c in summary.values()),
            "temporal_acceptance": acceptance,
            "elapsed_seconds": round(previous_elapsed + time.monotonic() - started, 1),
            "results": list(results.values())})

    print(f"Selected {len(samples)} questions; build={args.build_parallel}, QA={args.qa_parallel}, judge={args.judge_parallel}", flush=True)
    print(f"Checkpoint: {output}; build logs: {log_dir}", flush=True)
    client = connect_neo4j(config)
    todo = []
    try:
        for sample in samples:
            qid = sample["question_id"]
            manifest = completed_build(sample, config, client)
            if manifest:
                results[qid].update(manifest["result"], skipped_build=True)
                results[qid].pop("build_error", None)
                if manifest["fingerprint"] != fingerprint(sample, config):
                    results[qid]["reused_from_previous_build_settings"] = True
                    results[qid]["build_config"] = manifest['result'].get('build_config') or {
                        "build_version": previous_settings["build_version"] if reuse_source else None,
                        "fragment_max_length": previous_settings["fragment_max_length"] if reuse_source else None,
                        "session_boundary_llm": previous_settings["session_boundary_llm"] if reuse_source else None}
            else:
                # Invalidate answers scored against a deleted / incomplete graph.
                results[qid] = {key: results[qid][key] for key in ("question_id", "question_type", "question", "expected_answer")}
                if args.skip_build:
                    results[qid].update(build_ok=False, build_error="No validated completion manifest")
                else:
                    todo.append(sample)
    finally:
        client.close()
    checkpoint()
    pool = None
    def terminate_signal(signum, frame):
        checkpoint("interrupted")
        if pool:
            for worker in list(pool._processes.values()):
                worker.terminate()
        # Executor threads otherwise keep Python alive during outstanding HTTP
        # calls. QA/judge never write cache; the controller checkpoint is saved.
        os._exit(128 + signum)
    signal.signal(signal.SIGTERM, terminate_signal)
    signal.signal(signal.SIGINT, terminate_signal)
    try:
        if todo:
            pool = ProcessPoolExecutor(max_workers=args.build_parallel,
                                       mp_context=multiprocessing.get_context("spawn"))
            futures = {pool.submit(build_one, sample, args.model, settings, str(log_dir)): sample for sample in todo}
            done = 0
            while futures:
                ready, _ = wait(futures, timeout=30, return_when=FIRST_COMPLETED)
                if not ready:
                    print(f"Build running: {len(futures)} pending (see per-question logs)", flush=True)
                for future in ready:
                    sample = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as error:
                        result = {"build_ok": False, "build_error": f"Worker failed: {error}"}
                    results[sample["question_id"]].update(result)
                    checkpoint()
                    done += 1
                    print(f"Build [{done}/{len(todo)}] {sample['question_id']}: {result.get('build_ok')} {result.get('build_error', '')}", flush=True)
            pool.shutdown()
            pool = None
        if not args.skip_qa:
            run_qa_judge(samples, results, args, settings, checkpoint)
        summary = summarize(results)
        if any(c["errors"] for c in summary.values()):
            status = "failed"
        else:
            status = "build_complete" if args.skip_qa else "qa_complete" if args.skip_judge else "complete"
        checkpoint(status)
        for question_type, counts in summary.items():
            print(f"{question_type}: {counts['correct']}/{counts['total']} = {counts['accuracy']:.2%}; scored={counts['scored']}, errors={counts['errors']}", flush=True)
        return 1 if status == "failed" else 0
    except BaseException:
        checkpoint("interrupted")
        if pool:
            workers = list(pool._processes.values())
            for worker in workers:
                worker.terminate()
            for worker in workers:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.kill()
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        run_lock.close()


if __name__ == "__main__":
    sys.exit(main())
