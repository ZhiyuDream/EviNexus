"""Resource profile harness for the DS v4 QA baseline.

Runs the full 1540-question QA with the production config and records:
- effective_config.json / environment.json
- memory_samples.csv (20ms RSS+NVML, 1s PSS/USS)
- question_events.jsonl
- storage_manifest.csv
- summary.json
Usage:
  python experiment/profile_qa_resources.py --parallel 50 --output-dir benchmark_results/resource_profile/<ts>_p50
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
CACHE_ROOT = ROOT / 'locomo_dsv4_build_20261114/cache'
QUERY_NPZ = ROOT / 'locomo_bge_m3_cache_20261112/locomo_questions_bge_m3.npz'
RERANKER = '/data/users/zzy/.tmp/models/BAAI/bge-reranker-v2-m3'
PACK = PROJECT / 'experiment/prompt_versions/locomo_dsv4_full_20261114/v2/prompt_pack.json'
GRAPH_PREFIX = 'locomo_dsv4_t30_20261114'


def now_pair():
    return time.time(), time.monotonic()


class Sampler(threading.Thread):
    def __init__(self, path, pids, gpu_devices=(0,), interval_ms=20):
        super().__init__(daemon=True)
        self.path = path
        self.pids = list(pids)
        self.gpu_devices = list(gpu_devices)
        self.interval = interval_ms / 1000.0
        self.stop_event = threading.Event()
        self.stage = 'init'
        self.rows = 0
        self.nvml_ok = False
        self.nvml_error = None
        self.psutil_ok = False
        try:
            import psutil
            self.psutil = psutil
            self.psutil_ok = True
        except ImportError:
            self.psutil = None
        try:
            import pynvml
            self.pynvml = pynvml
            pynvml.nvmlInit()
            self.nvml_ok = True
        except Exception as e:
            self.nvml_error = str(e)
            self.pynvml = None

    def set_stage(self, stage):
        self.stage = stage

    def run(self):
        header = ['wall_ts', 'monotonic_s', 'pid', 'role', 'stage', 'rss_bytes', 'pss_bytes',
                  'uss_bytes', 'gpu_index', 'gpu_used_bytes', 'nvml_error']
        with self.path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            next_pss = 0.0
            while not self.stop_event.is_set():
                wall, mono = now_pair()
                for pid in self.pids:
                    role = f'qa_pid_{pid}'
                    rss = pss = uss = None
                    if self.psutil_ok:
                        try:
                            proc = self.psutil.Process(pid)
                            rss = proc.memory_info().rss
                        except Exception:
                            rss = None
                        if mono >= next_pss:
                            try:
                                full = proc.memory_full_info()
                                pss = getattr(full, 'pss', None)
                                uss = getattr(full, 'uss', None)
                            except Exception:
                                pss = uss = None
                    gpu_rows = []
                    # GPU采样走nvidia-smi子进程（NVML线程内调用在本环境会死锁）
                    if mono >= getattr(self, '_next_gpu', 0.0):
                        self._next_gpu = mono + 1.0
                        self._gpu_cache = self._query_nvidia_smi(pid)
                    cached = getattr(self, '_gpu_cache', {})
                    for dev in self.gpu_devices:
                        gpu_rows.append((dev, cached.get(dev)))
                    if not gpu_rows:
                        gpu_rows = [(None, None)]
                    for dev, used in gpu_rows:
                        writer.writerow([wall, mono, pid, role, self.stage, rss, pss, uss,
                                         dev, used, self.nvml_error])
                        self.rows += 1
                if mono >= next_pss:
                    next_pss = mono + 1.0
                if self.rows % 50 == 0:
                    f.flush()
                time.sleep(self.interval)

    def _query_nvidia_smi(self, pid):
        """Return {gpu_index: used_bytes} for this pid via nvidia-smi subprocess."""
        result = {}
        try:
            uuid_to_idx = {}
            if not hasattr(self, '_uuid_to_idx'):
                gpu_out = subprocess.run(
                    ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
                    capture_output=True, text=True, timeout=5)
                for line in gpu_out.stdout.strip().splitlines():
                    parts = [x.strip() for x in line.split(',')]
                    if len(parts) == 2:
                        uuid_to_idx[parts[1]] = int(parts[0])
                self._uuid_to_idx = uuid_to_idx
            uuid_to_idx = self._uuid_to_idx
            out = subprocess.run(
                ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5)
            for line in out.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) < 3:
                    continue
                uuid, p, mem = parts[0], parts[1], parts[2]
                if str(pid) == p and uuid in uuid_to_idx:
                    try:
                        result[uuid_to_idx[uuid]] = int(float(mem)) * 1024 * 1024
                    except ValueError:
                        pass
        except Exception as e:
            self.nvml_error = f'nvidia-smi: {e}'
        return result

    def stop(self):
        self.stop_event.set()


def stage_marker(stage, events):
    wall, mono = now_pair()
    events.append({'stage': stage, 'wall_ts': wall, 'monotonic_s': mono})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--parallel', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    dotenv = __import__('dotenv').dotenv_values('/data/users/zzy/RUC/.env')
    os.environ.update({k: v for k, v in dotenv.items() if v is not None})
    os.environ.update(CACHE_DIR=str(CACHE_ROOT), NEO4J_URI='neo4j://localhost:7687',
        MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000',
        DEEPSEEK_QA_MODEL='deepseek-flash', DEEPSEEK_THINKING_MODE='disabled',
        DEEPSEEK_MAX_OUTPUT_TOKENS='8192', CUDA_VISIBLE_DEVICES='0', RERANKER_DEVICE='cuda:0',
        EMBEDDING_PROVIDER='local', EMBEDDING_MODEL='/data/users/zzy/.tmp/models/BAAI/bge-m3',
        LOCAL_EMBEDDING_DEVICE='cuda:0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')

    from config import Config
    official_key = os.environ['DEEPSEEK_API_KEY']
    original_post_init = Config.__post_init__
    def experiment_post_init(instance):
        instance.llm_api_key = official_key
        instance.llm_base_url = 'https://api.deepseek.com'
        instance.llm_provider = 'deepseek'
        instance.llm_model = 'deepseek-flash'
        instance.llm_config = None
        original_post_init(instance)
    Config.__post_init__ = experiment_post_init

    from experiment import run_locomo_fragment_access as runner
    runner.configure_recursive_layer_qa()
    from experiment.run_locomo_detail_grounding import (frozen_experiment, load_prompt_pack,
        judge_model_override, enhanced_prompt)
    from experiment.run_locomo_ablation import VARIANTS, set_variant_environment
    from experiment.qa_recall_policy import apply_initial_recall_policy
    from experiment.qa_ablation_views import ablation_flags
    from experiment.test_qa import test_qa
    from core.search.answer import AnswerGenerator
    from unittest.mock import patch

    original_plan = frozen_experiment()
    rules, pack_identity = load_prompt_pack(PACK)
    options = {**original_plan['qa_options']['full_2'], **ablation_flags('none'),
               'QA_CAPTURE_CONTEXT': 'false', 'QA_GRAPH_EXPANSION_DEPTH': '2'}
    VARIANTS['profile_arm'] = {'prefix': GRAPH_PREFIX, 'qa': options}
    set_variant_environment('profile_arm')

    sampler = Sampler(out / 'memory_samples.csv', [os.getpid()], gpu_devices=(0,), interval_ms=20)
    events = []
    stage_marker('process_start', events)
    sampler.start()

    # ---------- effective config & environment ----------
    effective = {
        'qa_model': 'deepseek-flash (DeepSeek-V4.1-Flash-1017, non-thinking)',
        'judge_model': 'deepseek-flash',
        'embedding_model': 'BAAI/bge-m3 (local, cuda:0)',
        'initial_recall': 'FAISS all-layer Top-64 then BAAI/bge-reranker-v2-m3 cross-encoder -> Top-20 (GPU)',
        'fused_answer_decision': 'single LLM call returns answer+coverage+retrieval; needs_repair computed by system consistency check',
        'graph_expansion': {'bfs': True, 'max_hops': 2, 'max_answer_rounds': 2,
                            'returned_endpoint_limit': 50, 'within_hop_order': 'node_id_lexicographic',
                            'exclude_semantics': 'held nodes pass-through allowed, filtered before new endpoints; seeds re-selectable'},
        'structured_nodes_context': 'layer>=1 full content, no token cap',
        'edges_cap': 20,
        'fragment_window': {'tokenizer': 'o200k_base', 'token_budget': 8000, 'max_fragments': 12,
                            'max_blocks': 64, 'blocks_per_fragment': 8, 'block_tokens': 1400,
                            'overlap': False, 'ranker': 'weighted_terms'},
        'repair': {'trigger': 'consistency issue + remaining budget', 'max_per_question': 1,
                   'feedback_fields': ['issues', 'previous_answer', 'previous_retrieval']},
        'entity_strength_alpha': 0.0,
        'parallel': args.parallel,
        'cache_root': str(CACHE_ROOT), 'graph_prefix': GRAPH_PREFIX,
        'prompt_pack': str(PACK), 'query_embedding_cache': str(QUERY_NPZ),
        'launch_command': ' '.join(sys.argv),
    }
    (out / 'effective_config.json').write_text(json.dumps(effective, ensure_ascii=False, indent=1))

    import psutil as ps
    import torch
    import faiss
    gpu_names, driver = [], None
    try:
        import pynvml
        pynvml.nvmlInit()
        gpu_names = [pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(i)).decode()
                     for i in range(pynvml.nvmlDeviceGetCount())]
        driver = pynvml.nvmlSystemGetDriverVersion().decode()
    except Exception as e:
        driver = f'nvml_error: {e}'
    env = {
        'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT,
                                     capture_output=True, text=True).stdout.strip(),
        'python': sys.version, 'torch': torch.__version__, 'faiss': getattr(faiss, '__version__', 'unknown'),
        'psutil': ps.__version__, 'cpu': platform.processor(), 'cpu_count': os.cpu_count(),
        'ram_total_bytes': ps.virtual_memory().total, 'gpu_names': gpu_names,
        'nvml_driver': driver, 'torch_cuda': torch.version.cuda,
        'reranker_device': 'cuda:0', 'reranker_dtype': 'float32(default)',
        'embedding_device': 'cuda:0', 'embedding_dtype': 'float32(default)',
        'launch_command': ' '.join(sys.argv),
    }
    (out / 'environment.json').write_text(json.dumps(env, ensure_ascii=False, indent=1))

    # ---------- load models + index ----------
    original_build = AnswerGenerator._build_answer_prompt
    def build(instance, question, context, modules):
        return enhanced_prompt(original_build(instance, question, context, modules), context, 'detail_time', **rules)

    qa_result_path = out / 'qa_results.json'
    qa_started_wall = qa_started_mono = None
    try:
        with judge_model_override('deepseek-flash'), apply_initial_recall_policy(
                'global_layer2', 20, defer_navigation=True, rerank_candidate_k=64,
                reranker_model=RERANKER, query_embedding_cache=str(QUERY_NPZ),
                query_embedding_model='BAAI/bge-m3'), \
                patch.object(AnswerGenerator, '_build_answer_prompt', build):
            stage_marker('models_and_index_loaded', events)
            # ---------- warmup（独立阶段，不计入QA统计） ----------
            from sentence_transformers import CrossEncoder, SentenceTransformer
            warm_ce = CrossEncoder(RERANKER, device='cuda:0')
            warm_ce.predict([['warmup', 'warmup']], batch_size=1, show_progress_bar=False)
            warm_emb = SentenceTransformer('/data/users/zzy/.tmp/models/BAAI/bge-m3', device='cuda:0')
            warm_emb.encode(['warmup'], convert_to_numpy=True)
            del warm_ce, warm_emb
            stage_marker('warmup_done', events)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(0)
            qa_started_wall, qa_started_mono = now_pair()
            stage_marker('qa_start', events)
            result = test_qa(dataset_path=str(PROJECT / 'locomo/data/locomo10.json'),
                model='deepseek-flash', parallel=args.parallel,
                all_conversations=True, strict_api_errors=False,
                output_file=str(qa_result_path), resume=False)
            qa_end_wall, qa_end_mono = now_pair()
            stage_marker('qa_end', events)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
    finally:
        qa_end_wall, qa_end_mono = now_pair()
        if not any(e['stage'] == 'qa_end' for e in events):
            stage_marker('qa_end', events)
        sampler.stop()

    # ---------- question events ----------
    with (out / 'question_events.jsonl').open('w') as f:
        for c in result['conversation_results']:
            for q in c['result']['results']:
                t = q.get('timing') or {}
                st = q.get('stats') or {}
                qu = (q.get('question_usage') or {}).get('total') or {}
                f.write(json.dumps({
                    'conversation': c['conversation_idx'], 'index': q['index'],
                    'qa_seconds': t.get('qa_seconds'), 'judge_seconds': t.get('judge_seconds'),
                    'qa_and_judge_seconds': t.get('qa_and_judge_seconds'),
                    'submission_to_scored_seconds': t.get('submission_to_scored_seconds'),
                    'expansion_calls': st.get('expansion_calls'),
                    'repair_calls': st.get('retrieval_plan_repair_calls'),
                    'expanded_nodes': st.get('expanded_nodes'),
                    'total_llm_calls': st.get('total_llm_calls'),
                    'api_usage': qu,
                    'evaluation': q.get('evaluation'),
                }, ensure_ascii=False) + '\n')

    # ---------- torch allocator peaks ----------
    torch_peaks = {}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch_peaks = {
            'memory_allocated_bytes': torch.cuda.memory_allocated(0),
            'memory_reserved_bytes': torch.cuda.memory_reserved(0),
            'max_memory_allocated_bytes': torch.cuda.max_memory_allocated(0),
            'max_memory_reserved_bytes': torch.cuda.max_memory_reserved(0),
        }
    (out / 'torch_peaks.json').write_text(json.dumps(torch_peaks, indent=1))

    # ---------- storage manifest ----------
    manifest_rows = []
    for cache_dir in sorted(CACHE_ROOT.glob('locomo_dsv4_t30_20261114_*/')):
        conv = cache_dir.name.rsplit('_', 1)[-1]
        for file in sorted(cache_dir.rglob('*')):
            if not file.is_file():
                continue
            size = file.stat().st_size
            kind = ('faiss_index' if file.name == 'faiss_index.bin'
                    else 'embeddings' if file.suffix == '.npy'
                    else 'nodes_edges' if file.name == 'cache.json'
                    else 'metadata')
            manifest_rows.append({'category': kind, 'path': str(file),
                                  'bytes': size, 'conversation': conv})
    manifest_rows.append({'category': 'benchmark_file', 'path': str(PROJECT / 'locomo/data/locomo10.json'),
                          'bytes': (PROJECT / 'locomo/data/locomo10.json').stat().st_size, 'conversation': 'all'})
    for label, path in (('model_bge_m3', Path('/data/users/zzy/.tmp/models/BAAI/bge-m3')),
                        ('model_reranker', Path('/data/users/zzy/.tmp/models/BAAI/bge-reranker-v2-m3')),
                        ('query_embedding_cache', QUERY_NPZ)):
        size = sum(f.stat().st_size for f in path.rglob('*') if f.is_file()) if path.is_dir() else path.stat().st_size
        manifest_rows.append({'category': label, 'path': str(path), 'bytes': size, 'conversation': 'shared'})
    neo4j_data = PROJECT / 'storage/neo4j/data/databases/neo4j'
    if neo4j_data.exists():
        size = sum(f.stat().st_size for f in neo4j_data.rglob('*') if f.is_file())
        manifest_rows.append({'category': 'neo4j_db_dir', 'path': str(neo4j_data),
                              'bytes': size, 'conversation': 'shared',
                              'note': 'neo4j community; whole-db dir incl other namespaces; per-namespace size not exposed by API'})
    with (out / 'storage_manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['category', 'path', 'bytes', 'conversation', 'note'])
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow({**row, 'note': row.get('note', '')})

    # ---------- summary ----------
    samples = list(csv.DictReader((out / 'memory_samples.csv').open()))
    qa_start_mono = next(e['monotonic_s'] for e in events if e['stage'] == 'qa_start')
    qa_end_mono = events[-1]['monotonic_s']

    def stats(rows, start=None, end=None):
        if start is not None:
            rows = [r for r in rows if r['monotonic_s'] >= start]
        if end is not None:
            rows = [r for r in rows if r['monotonic_s'] <= end]
        rows = sorted(rows, key=lambda r: r['monotonic_s'])
        weighted, prev_t, prev_v, peak, n = 0.0, None, None, 0, 0
        total_dur = 0.0
        for r in rows:
            v = r['value']
            t = r['monotonic_s']
            if v is None:
                continue
            if prev_t is not None:
                dur = max(0.0, t - prev_t)
                weighted += prev_v * dur
                total_dur += dur
            prev_t, prev_v = t, v
            peak = max(peak, v)
            n += 1
        return {'mean': (weighted / total_dur if total_dur else None), 'peak': peak or None,
                'n_samples': n, 'total_seconds': total_dur}

    summary = {
        'parallel': args.parallel,
        'qa_interval_seconds': qa_end_mono - qa_start_mono,
        'questions': sum(len(c['result']['results']) for c in result['conversation_results']),
        'events': events,
        'nvml_error': sampler.nvml_error,
        'rss_main': stats([{'monotonic_s': float(r['monotonic_s']), 'value': int(r['rss_bytes']) if r['rss_bytes'] else None} for r in samples], qa_start_mono, qa_end_mono),
        'gpu_main': stats([{'monotonic_s': float(r['monotonic_s']), 'value': int(r['gpu_used_bytes']) if r['gpu_used_bytes'] else None} for r in samples], qa_start_mono, qa_end_mono),
        'pss_main': stats([{'monotonic_s': float(r['monotonic_s']), 'value': int(r['pss_bytes']) if r['pss_bytes'] else None} for r in samples], qa_start_mono, qa_end_mono),
        'uss_main': stats([{'monotonic_s': float(r['monotonic_s']), 'value': int(r['uss_bytes']) if r['uss_bytes'] else None} for r in samples], qa_start_mono, qa_end_mono),
        'torch_peaks': torch_peaks,
        'storage_cache_total_bytes': sum(r['bytes'] for r in manifest_rows if r['category'] in ('faiss_index', 'embeddings', 'nodes_edges', 'metadata')),
        'storage_neo4j_dir_bytes': sum(r['bytes'] for r in manifest_rows if r['category'] == 'neo4j_db_dir'),
        'storage_benchmark_bytes': sum(r['bytes'] for r in manifest_rows if r['category'] == 'benchmark_file'),
        'storage_model_weights_bytes': {label: sum(r['bytes'] for r in manifest_rows if r['category'] == label) for label in ('model_bge_m3', 'model_reranker')},
        'storage_faiss_bytes': sum(r['bytes'] for r in manifest_rows if r['category'] == 'faiss_index'),
        'storage_by_conversation': {c: sum(r['bytes'] for r in manifest_rows if r['conversation'] == c) for c in sorted({r['conversation'] for r in manifest_rows})},
        'note': 'mean is time-weighted over 20ms samples; peak is max sample in QA interval',
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps({'parallel': args.parallel, 'questions': summary['questions'],
                      'qa_seconds': summary['qa_interval_seconds'],
                      'rss_main_mean': summary['rss_main']['mean'], 'rss_main_peak': summary['rss_main']['peak'],
                      'gpu_main_mean': summary['gpu_main']['mean'], 'gpu_main_peak': summary['gpu_main']['peak'],
                      'storage_total': summary['storage_cache_total_bytes']}, indent=1))


if __name__ == '__main__':
    main()
