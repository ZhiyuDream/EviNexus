"""Restore QA caches from an isolated, read-only Neo4j store; no model calls."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')
import hashlib
import json
from pathlib import Path
import sys
import time
import subprocess
import numpy as np
import faiss
from neo4j import GraphDatabase

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from core.infrastructure.cache import UnifiedCache
from experiment.run_longmemeval import atomic_json, make_config, fingerprint, CACHE_FILES

ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
CACHE = ROOT / 'restored_lme_cache'
URI = 'bolt://127.0.0.1:7688'


def main():
    baseline = json.loads((ROOT / 'lme_baseline_430.json').read_text())
    historical = json.loads((PROJECT / 'experiment/results/lme_layer_inspection_20261014.json').read_text())
    expected = {'lme_' + r['question_id']: r for r in historical['samples']}
    assert len(expected) == 430 and sum(r['total_nodes'] for r in expected.values()) == 606996
    shard = os.getenv('LME_RESTORE_SHARD')
    if shard:
        ordinal, total = map(int, shard.split('/'))
        expected = {ns: value for index, (ns, value) in enumerate(expected.items()) if index % total == ordinal}
    samples = {r['question_id']: r for r in json.loads(Path('/data/users/zzy/RUC/datasets/longmemeval/longmemeval_s').read_text())}
    rows = {r['question_id']: r for r in baseline['results']}
    driver = GraphDatabase.driver(URI, auth=None, max_connection_pool_size=4)
    started = time.monotonic()
    state = {'status': 'checking', 'pid': os.getpid(), 'uri': URI, 'no_model_calls': True}
    status_path = ROOT / (f'restore_shard_{ordinal}_status.json' if shard else 'restore_status.json')
    atomic_json(status_path, state)
    try:
        with driver.session() as session:
            actual = session.run('MATCH(n) WHERE n.namespace IN $names RETURN n.namespace AS namespace,n.layer AS layer,count(n) AS count', names=list(expected)).data()
            layers = {ns: {} for ns in expected}
            for r in actual:
                layers[r['namespace']][str(r['layer'])] = r['count']
            assert all(layers[ns] == expected[ns]['layers'] for ns in expected), 'Historical per-layer graph counts differ'
            vector_counts = {r['ns']: r['vectors'] for r in session.run(
                'MATCH(n) WHERE n.namespace IN $names RETURN n.namespace AS ns,count(n.embedding) AS vectors', names=list(expected))}
            pending = [ns for ns in expected if not (CACHE / ns / 'lme_complete.json').exists()]
            nodes = {ns: {} for ns in pending}
            edges = {ns: {} for ns in pending}
            arrays = {}
            positions = {ns: 0 for ns in pending}
            for ns in pending:
                directory = CACHE / ns
                directory.mkdir(parents=True, exist_ok=True)
                arrays[ns] = np.lib.format.open_memmap(directory / 'embeddings.npy', mode='w+', dtype=np.float32,
                                                      shape=(vector_counts[ns], 1536))
            result = session.run('MATCH(n) WHERE n.namespace IN $names RETURN properties(n) AS props', names=pending)
            done = 0
            for record in result:
                props = dict(record['props'])
                ns = props['namespace']; node_id = props['id']; idx = positions[ns]
                assert node_id not in nodes[ns]
                raw_vector = props.pop('embedding', None)
                if raw_vector is not None:
                    vector = np.asarray(raw_vector, dtype=np.float32)
                    assert vector.shape == (1536,) and np.isfinite(vector).all()
                    assert abs(float(np.linalg.norm(vector)) - 1) < 0.01
                    arrays[ns][idx] = vector
                    positions[ns] += 1
                else:
                    assert not props.get('content'), 'Nonempty node lacks original embedding'
                    idx = -1
                content_hash = hashlib.md5(props.get('content', '').encode()).hexdigest()
                nodes[ns][node_id] = {**props, 'embedding_idx': idx, 'content_hash': content_hash}
                done += 1
                if done % 5000 == 0:
                    state.update(status='exporting_nodes', nodes=done, elapsed_seconds=round(time.monotonic() - started, 1))
                    atomic_json(status_path, state)
                    print('NODES', done, flush=True)
            for ns in pending:
                assert positions[ns] == vector_counts[ns] and len(nodes[ns]) == expected[ns]['total_nodes']
                arrays[ns].flush(); arrays[ns]._mmap.close()
            arrays.clear()
            result = session.run('MATCH(a)-[r]->(b) WHERE a.namespace IN $names AND b.namespace=a.namespace '
                                 'RETURN a.namespace AS ns,a.id AS source,b.id AS target,type(r) AS type,properties(r) AS props,elementId(r) AS rid', names=pending)
            edge_count = 0
            for record in result:
                ns = record['ns']; edge_id = 'restored_' + record['rid']
                assert record['source'] in nodes[ns] and record['target'] in nodes[ns]
                edges[ns][edge_id] = {**dict(record['props']), 'id': edge_id, 'source': record['source'],
                    'target': record['target'], 'type': record['type'], 'embedding_idx': -1, 'content_hash': ''}
                edge_count += 1
                if edge_count % 20000 == 0:
                    state.update(status='exporting_edges', nodes=done, edges=edge_count)
                    atomic_json(status_path, state)
        accepted = dict(baseline['settings'].get('accepted_build_fingerprints', {}))
        for number, ns in enumerate(expected, 1):
            qid = ns[4:]
            directory = CACHE / ns
            if ns in nodes:
                cache = UnifiedCache(str(CACHE), ns)
                cache.cache['nodes'] = nodes.pop(ns)
                cache.cache['edges'] = edges.pop(ns)
                cache.content_hash_to_idx = {n['content_hash']: n['embedding_idx'] for n in cache.cache['nodes'].values() if n['embedding_idx'] >= 0}
                matrix = np.asarray(cache.embeddings, dtype=np.float32)
                cache.faiss_index = faiss.IndexFlatIP(1536)
                cache.faiss_index.add(matrix)
                cache.save()
                assert cache.faiss_index.ntotal == vector_counts[ns]
                assert len(cache.cache['nodes']) == expected[ns]['total_nodes']
                row = rows[qid]
                settings = dict(baseline['settings'])
                old_config = make_config('gpt-4.1-mini', settings)
                original = accepted.get(qid)
                if original and fingerprint(samples[qid], old_config) != original:
                    legacy = {**settings, 'build_version': 2, 'fragment_max_length': 30000,
                              'session_boundary_llm': False, 'content_filter_retries': 0}
                    legacy_config = make_config('gpt-4.1-mini', legacy)
                    assert fingerprint(samples[qid], legacy_config) == original, f'Unknown original build identity {qid}'
                    settings = legacy
                config = make_config('gpt-4.1-mini', settings)
                config.neo4j_uri = URI
                restored_fingerprint = fingerprint(samples[qid], config)
                build = {k: v for k, v in row.items() if k.startswith('build_') or k in ('question_id', 'namespace')}
                build.update(build_ok=True, build_config={k: settings[k] for k in ('build_version', 'fragment_max_length', 'session_boundary_llm')})
                atomic_json(directory / 'lme_complete.json', {
                    'fingerprint': restored_fingerprint,
                    'graph_counts': {'nodes': expected[ns]['total_nodes'], 'fragments': expected[ns]['layers']['0']},
                    'files': {name: (directory / name).stat().st_size for name in CACHE_FILES}, 'result': build,
                    'restoration': {'source': URI, 'historical_layer_counts_match': True, 'vectors': 'original Neo4j embeddings',
                                    'faiss_reindexed': True, 'edge_ids_reconstructed': True, 'no_model_calls': True}})
                del cache, matrix
            accepted[qid] = json.loads((directory / 'lme_complete.json').read_text())['fingerprint']
            state.update(status='saving_caches', completed_namespaces=number)
            atomic_json(status_path, state)
        baseline['settings']['accepted_build_fingerprints'] = accepted
        if shard:
            state.update(status='complete', completed_namespaces=len(expected))
            atomic_json(status_path, state)
            return
        atomic_json(ROOT / 'lme_baseline_restored.json', baseline)
        atomic_json(ROOT / 'lme_recovery.json', {'CACHE_DIR': str(CACHE), 'NEO4J_URI': URI})
        hashes = {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in CACHE.glob('lme_*/lme_complete.json')}
        assert len(hashes) == 430
        atomic_json(ROOT / 'lme_manifest_hashes.json', hashes)
        atomic_json(ROOT / 'data_availability.json', {'lme_ready': True, 'restored_from_original_store': True,
                    'namespaces': 430, 'nodes': 606996, 'note': 'FAISS indices rebuilt from original vectors; fresh baseline QA required'})
        state.update(status='complete', completed_namespaces=430, elapsed_seconds=round(time.monotonic() - started, 1))
        atomic_json(status_path, state)
        from experiment.run_strategy_sweep import attach_lme_jobs
        attach_lme_jobs()
        print('RESTORED 430 namespaces; no LLM or embedding calls', flush=True)
    except BaseException as error:
        state.update(status='failed', error=str(error))
        atomic_json(status_path, state)
        raise
    finally:
        driver.close()


def parallel_restore():
    processes = []
    for i in range(4):
        env = os.environ.copy(); env['LME_RESTORE_SHARD'] = f'{i}/4'
        with (ROOT / f'restore_shard_{i}.log').open('a', buffering=1) as log:
            process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve())],
                cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        processes.append(process)
    while any(p.poll() is None for p in processes):
        progress = []
        for i in range(4):
            path = ROOT / f'restore_shard_{i}_status.json'
            if path.exists():
                progress.append(json.loads(path.read_text()))
        atomic_json(ROOT / 'restore_status.json', {'status': 'parallel_restore', 'pid': os.getpid(),
            'workers': [p.pid for p in processes], 'shards': progress, 'no_model_calls': True})
        time.sleep(10)
    if any(p.returncode != 0 for p in processes):
        atomic_json(ROOT / 'restore_status.json', {'status': 'failed', 'reason': 'Inspect shard logs',
                    'exit_codes': [p.returncode for p in processes]})
        raise RuntimeError('Cache recovery shard failed')
    main()


if __name__ == '__main__':
    parallel_restore() if '--parallel' in sys.argv else main()
