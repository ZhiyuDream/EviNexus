"""LOC OMO DS-V4.1-Flash fresh build: real LLM fragment splitting, no time resolution.

Changes vs the 20261109 t30 GPT build:
- Build model: deepseek-flash (DeepSeek-V4.1-Flash-1017), non-thinking
- Fragment source: LLM splitting enabled (LLM_SPLIT_ON_SESSION_CHANGE=true)
- Layer2 time resolution disabled by default (LAYER2_TIME_RESOLUTION not set)
- Embedding: local BGE-M3 everywhere (zero embedding API cost)
- Abstraction threshold 30 (same as t30 graph), all other prompts/settings unchanged

Per-conversation accounting files feed build_api_summary aggregation.
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
OUTPUT = ROOT / 'locomo_dsv4_build_20261114'
CACHE = OUTPUT / 'cache'
ACCOUNTING = OUTPUT / 'build_accounting'
PREFIX = 'locomo_dsv4_t30_20261114'
PROFILE = 'locomo_dsv4_t30_v1_20261114'
BGE_M3 = '/data/users/zzy/.tmp/models/BAAI/bge-m3'


def configure_environment():
    os.environ.update({
        'NEO4J_URI': 'neo4j://localhost:7687',
        'MAX_RETRIES': '10',
        'API_TIMEOUT': '120',
        'BASE_DELAY': '2',
        'FRAGMENT_MAX_LENGTH': '6000',
        'ABSTRACTION_THRESHOLD': '30',
        'STRICT_API_ERRORS': 'true',
        'LLM_SPLIT_ON_SESSION_CHANGE': 'true',
        'EMBEDDING_PROVIDER': 'local',
        'EMBEDDING_MODEL': BGE_M3,
        'LOCAL_EMBEDDING_DEVICE': 'cuda:0',
        'DEEPSEEK_QA_MODEL': 'deepseek-flash',
        'DEEPSEEK_THINKING_MODE': 'disabled',
        'DEEPSEEK_MAX_OUTPUT_TOKENS': '8192',
        'CACHE_DIR': str(CACHE),
        'LOCOMO_NAMESPACE_PREFIX': PREFIX,
        'LOCOMO_BUILD_DEEPSEEK_OFFICIAL': 'true',
    })
    os.environ.pop('LAYER2_TIME_RESOLUTION', None)
    from dotenv import load_dotenv
    load_dotenv(PROJECT.parent / '.env')
    if not os.environ.get('DEEPSEEK_API_KEY'):
        load_dotenv(PROJECT / '.env')
    official_key = os.environ.get('DEEPSEEK_API_KEY', '')
    assert official_key, 'DEEPSEEK_API_KEY required in .env'

    from config import Config
    original_post_init = Config.__post_init__

    def experiment_post_init(instance):
        instance.llm_api_key = official_key
        instance.llm_base_url = 'https://api.deepseek.com'
        instance.llm_provider = 'deepseek'
        instance.llm_model = 'deepseek-flash'
        instance.llm_config = None
        instance.embedding_api_key = ''
        instance.embedding_provider = 'local'
        instance.embedding_model = BGE_M3
        instance.embedding_config = None
        original_post_init(instance)

    Config.__post_init__ = experiment_post_init
    probe = Config()
    assert probe.llm_config.get_api_key() == official_key
    assert probe.llm_config.get_base_url() == 'https://api.deepseek.com'
    assert probe.embedding_config.provider == 'local'
    assert probe.llm_split_on_session_change is True


def existing_complete(index):
    """复用本轮profile已完成的构建：accounting complete + cache存在 + neo4j有节点。"""
    candidates = sorted(ACCOUNTING.glob(f'conv_{index}_*.json'),
                        key=lambda f: f.stat().st_mtime, reverse=True)
    if not candidates:
        return None
    record = json.loads(candidates[0].read_text())
    if record.get('status') != 'complete':
        return None
    if not (CACHE / f'{PREFIX}_{index}' / 'cache.json').exists():
        return None
    from config import Config
    from core.infrastructure.neo4j_client import Neo4jClient
    client = Neo4jClient()
    client.connect()
    rows = client.execute_read(
        "MATCH (n) WHERE n.namespace = $ns RETURN count(*) AS c", {'ns': f'{PREFIX}_{index}'})
    client.close()
    if not rows or rows[0]['c'] == 0:
        return None
    return record['wall_seconds']


def build_one(index):
    from clear import clear_neo4j
    namespace = f'{PREFIX}_{index}'
    reused = existing_complete(index)
    if reused is not None:
        print(f'BUILD_REUSED conv{index} wall={reused:.1f}s', flush=True)
        return index, reused
    directory = CACHE / namespace
    ACCOUNTING.mkdir(parents=True, exist_ok=True)
    accounting_file = ACCOUNTING / f'conv_{index}_{int(time.time())}.json'
    with (CACHE / f'{namespace}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not clear_neo4j(namespace):
            raise RuntimeError(f'Cannot clear {namespace}')
        if directory.exists():
            shutil.rmtree(directory)
        env = os.environ.copy()
        env['LOCOMO_BUILD_ACCOUNTING_FILE'] = str(accounting_file)
        log_path = OUTPUT / 'build' / f'conv_{index}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, 'w', encoding='utf-8') as log:
            process = subprocess.Popen([
                sys.executable, '-u', str(PROJECT / 'experiment/test_memory_building.py'),
                str(index), '--dataset', str(PROJECT / 'locomo/data/locomo10.json'),
                '--model', 'deepseek-flash',
            ], cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT,
               start_new_session=True)
            code = process.wait()
        if code != 0:
            raise RuntimeError(f'conv{index} build failed; see {log_path}')
        record = json.loads(accounting_file.read_text())
        if record.get('status') != 'complete':
            raise RuntimeError(f'conv{index} accounting status: {record.get("status")} {record.get("error")}')
        return index, record['wall_seconds']


def graph_counts():
    from config import Config
    from core.infrastructure.neo4j_client import Neo4jClient
    client = Neo4jClient()
    client.connect()
    rows = client.execute_read(
        "MATCH (n) WHERE n.namespace STARTS WITH $p RETURN n.layer AS layer, count(*) AS c ORDER BY n.layer",
        {'p': PREFIX})
    client.close()
    return {int(r['layer']): r['c'] for r in rows}


def aggregate(indices, calendar_seconds):
    latest = {}
    for f in ACCOUNTING.glob('conv_*.json'):
        conv = int(f.stem.split('_')[1])
        if conv not in latest or f.stat().st_mtime > latest[conv].stat().st_mtime:
            latest[conv] = f
    records = [json.loads(latest[i].read_text()) for i in indices if i in latest]
    assert len(records) == len(indices), f'missing accounting: {set(indices) - set(latest)}'
    assert all(r.get('status') == 'complete' for r in records)

    def sum_ops(op_names):
        agg = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'latency_seconds': 0.0}
        for r in records:
            for op in op_names:
                d = (r.get('usage_stats') or {}).get('by_operation', {}).get(op) or {}
                for k in ('calls', 'input_tokens', 'output_tokens'):
                    agg[k] += d.get(k, 0)
                agg['latency_seconds'] += d.get('latency_seconds', 0.0)
        return agg

    def sum_time(stage_names):
        total = 0.0
        for r in records:
            ts = r.get('time_stats') or {}
            for s in stage_names:
                v = ts.get(s)
                if isinstance(v, dict):
                    total += v.get('sum_seconds', v.get('seconds', 0.0))
                elif isinstance(v, (int, float)):
                    total += v
                elif isinstance(v, list):
                    total += sum(x for x in v if isinstance(x, (int, float)))
        return total

    emb = sum_ops(['embedding'])
    split = sum_ops(['fragment_splitting'])
    nearline = sum_ops(['layer1_extraction', 'layer2_extraction'])
    offline = sum_ops(['layer3_abstraction', 'layer4_abstraction', 'layer5_abstraction',
                       'layer6_abstraction', 'layer7_abstraction', 'layer8_abstraction',
                       'layer9_abstraction', 'layer10_abstraction',
                       'layer3_pattern', 'layer4_pattern'])
    llm = {'calls': 0, 'input_tokens': 0, 'output_tokens': 0, 'latency_seconds': 0.0}
    for r in records:
        for d in (r.get('usage_stats') or {}).get('by_operation', {}).values():
            if d.get('model', '') != 'embedding' and d.get('operation') != 'embedding':
                pass
    for r in records:
        by_op = (r.get('usage_stats') or {}).get('by_operation', {})
        for op, d in by_op.items():
            if op == 'embedding':
                continue
            for k in ('calls', 'input_tokens', 'output_tokens'):
                llm[k] += d.get(k, 0)
            llm['latency_seconds'] += d.get('latency_seconds', 0.0)

    wall_sum = sum(r['wall_seconds'] for r in records)
    layers = graph_counts()
    fragments = layers.get(0, 0)
    nodes = sum(layers.values())

    summary = {
        'profile': PROFILE,
        'model': 'deepseek-flash',
        'embedding': 'local BGE-M3 (cuda:0), zero embedding API cost',
        'conversations': len(records),
        'fragments': fragments,
        'nodes': nodes,
        'layers': layers,
        'calendar_wall_seconds': calendar_seconds,
        'worker_wall_sum_seconds': wall_sum,
        'operations': {
            'online_fragment_splitting_llm': split,
            'online_embedding_local': {'calls': emb['calls'], 'input_tokens': emb['input_tokens'],
                                       'latency_seconds': emb['latency_seconds'], 'api_cost_usd': 0.0},
            'nearline_layer1_layer2': nearline,
            'offline_layer3_plus': offline,
            'llm_total': llm,
        },
        'stage_seconds': {
            'fragment_processing': sum_time(['fragment_processing']),
            'layer1_processing': sum_time(['layer1_processing']),
            'layer2_processing': sum_time(['layer2_processing']),
            'layer3_processing': sum_time(['layer3_processing']),
        },
        'settings': {
            'llm_split_on_session_change': True,
            'layer2_time_resolution': False,
            'abstraction_threshold': 30,
            'fragment_max_length_chars': 6000,
        },
        'cost_note': 'DS flash official peak price input $0.30/M (cache miss) output $1.20/M; '
                     'off-peak half. Embedding local, API cost 0. Standard-price GPT comparison not applicable.',
    }
    from experiment.run_longmemeval import atomic_json
    atomic_json(OUTPUT / 'build_api_summary_20261114.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--indices', nargs='+', type=int, required=True)
    parser.add_argument('--parallel', type=int, default=10)
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    configure_environment()
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        futures = {executor.submit(build_one, index): index for index in args.indices}
        for future in as_completed(futures):
            index, wall = future.result()
            print(f'BUILD_OK conv{index} wall={wall:.1f}s', flush=True)
    calendar = time.time() - started
    summary = aggregate(args.indices, calendar)
    print(json.dumps({k: summary[k] for k in ('fragments', 'nodes', 'calendar_wall_seconds',
        'worker_wall_sum_seconds')}, ensure_ascii=False), flush=True)
    print(f'BUILD_SUMMARY {OUTPUT / "build_api_summary_20261114.json"}', flush=True)


if __name__ == '__main__':
    main()
