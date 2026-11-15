"""Re-embed frozen LOCOMO caches and all benchmark questions with local BGE-M3."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import faiss
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiment.qa_recall_policy import PersistentQueryEmbeddingCache
from experiment.run_longmemeval import atomic_json

ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
SOURCE = ROOT / 'locomo_recursive_patterns_threshold30_20261109/cache'
OUTPUT = ROOT / 'locomo_bge_m3_cache_20261112'
PREFIX = 'locomo_recursive_patterns_t30_20261109'
MODEL_ID = 'BAAI/bge-m3'
CACHE_FILES = ('cache.json', 'content_hash_map.json', 'embeddings.npy', 'faiss_index.bin')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(model, texts, batch_size):
    started = time.perf_counter()
    vectors = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=True).astype('float32')
    if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
        raise ValueError('Invalid BGE-M3 output')
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError('BGE-M3 vectors are not L2 normalized')
    return vectors, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('/data/users/zzy/.tmp/models/BAAI/bge-m3'))
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    assert args.batch_size > 0
    args.output = args.output.resolve()
    if (args.output / 'manifest.json').exists():
        raise FileExistsError('Use a new output directory; completed caches are immutable')
    cache_root = args.output / 'cache'
    cache_root.mkdir(parents=True, exist_ok=True)
    query_path = args.output / 'locomo_questions_bge_m3.npz'

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(args.model.resolve()), device=args.device, local_files_only=True)
    probe, _ = encode(model, ['A short retrieval probe.'], args.batch_size)
    dimension = probe.shape[1]
    if dimension != 1024:
        raise ValueError(f'Unexpected BGE-M3 dimension: {dimension}')

    namespaces = [f'{PREFIX}_{index}' for index in range(10)]
    source_hashes = {str(args.source / namespace / name): sha(args.source / namespace / name)
        for namespace in namespaces for name in CACHE_FILES}
    records = {}
    for namespace in namespaces:
        source_dir = args.source / namespace
        target_dir = cache_root / namespace
        target_dir.mkdir(parents=True, exist_ok=True)
        data = json.loads((source_dir / 'cache.json').read_text(encoding='utf-8'))
        hash_map = json.loads((source_dir / 'content_hash_map.json').read_text(encoding='utf-8'))
        old_vectors = np.load(source_dir / 'embeddings.npy')
        texts_by_index = {}
        for kind in ('nodes', 'edges'):
            for item in data[kind].values():
                index = item.get('embedding_idx', -1)
                if index < 0:
                    continue
                content = item.get('content', '')
                previous = texts_by_index.setdefault(index, content)
                if previous != content:
                    raise ValueError(f'Conflicting source content at {namespace} index {index}')
        if not texts_by_index or max(texts_by_index) >= len(old_vectors):
            raise ValueError(f'Invalid source vector references for {namespace}')
        old_indices = sorted(texts_by_index)
        remap = {old_index: new_index for new_index, old_index in enumerate(old_indices)}
        texts = [texts_by_index[old_index] for old_index in old_indices]
        vectors, seconds = encode(model, texts, args.batch_size)
        for kind in ('nodes', 'edges'):
            for item in data[kind].values():
                old_index = item.get('embedding_idx', -1)
                if old_index >= 0:
                    item['embedding_idx'] = remap[old_index]
                    if item.get('content_hash') and hash_map.get(item['content_hash']) != old_index:
                        raise ValueError(f'Content hash/index mismatch for {namespace}')
        hash_map = {content_hash: remap[old_index] for content_hash, old_index in hash_map.items()
            if old_index in remap}
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        data['metadata'].update(embedding_model=MODEL_ID, embedding_dim=dimension,
            source_embedding_model=data['metadata'].get('embedding_model'),
            source_embedding_dim=data['metadata'].get('embedding_dim'),
            embedding_normalized='l2', source_vectors=len(old_vectors),
            stale_vectors_removed=len(old_vectors) - len(old_indices))
        atomic_json(target_dir / 'cache.json', data)
        atomic_json(target_dir / 'content_hash_map.json', hash_map)
        np.save(target_dir / 'embeddings.npy', vectors)
        faiss.write_index(index, str(target_dir / 'faiss_index.bin'))
        if index.ntotal != len(vectors) or len(hash_map) > len(vectors):
            raise ValueError(f'Invalid rebuilt index for {namespace}')
        records[namespace] = {'nodes': len(data['nodes']), 'edges': len(data['edges']),
            'vectors': len(vectors), 'source_vectors': len(old_vectors),
            'stale_vectors_removed': len(old_vectors) - len(old_indices),
            'dimension': dimension, 'encode_seconds': seconds,
            **{name: sha(target_dir / name) for name in CACHE_FILES}}
        print(f'REEMBEDDED {namespace}: {len(vectors)} vectors in {seconds:.2f}s', flush=True)

    dataset_path = PROJECT / 'locomo/data/locomo10.json'
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    questions = {}
    for conversation in dataset:
        for row in conversation['qa']:
            if row.get('category') == 5:
                continue
            question = row['question']
            questions.setdefault(PersistentQueryEmbeddingCache.key(question), question)
    ordered = list(questions.items())
    question_vectors, question_seconds = encode(model, [question for _, question in ordered], args.batch_size)
    query_cache = PersistentQueryEmbeddingCache(query_path, MODEL_ID)
    for (_, question), vector in zip(ordered, question_vectors):
        query_cache.put(question, vector)
    query_cache.flush()
    restored = PersistentQueryEmbeddingCache(query_path, MODEL_ID)
    if len(restored.vectors) != len(ordered):
        raise ValueError('Persistent query cache count mismatch')
    for key, question in ordered[::max(1, len(ordered) // 20)]:
        np.testing.assert_array_equal(restored.get(question), query_cache.vectors[key])

    manifest = {'status': 'complete', 'recorded_at': datetime.now().isoformat(),
        'model_id': MODEL_ID, 'model_path': str(args.model.resolve()), 'dimension': dimension,
        'normalize_embeddings': True, 'device': args.device, 'batch_size': args.batch_size,
        'source_cache_root': str(args.source.resolve()), 'source_hashes': source_hashes,
        'cache_root': str(cache_root), 'namespaces': records,
        'dataset_sha256': sha(dataset_path), 'benchmark_questions': 1540,
        'unique_question_texts': len(ordered), 'query_cache_path': str(query_path),
        'query_cache_sha256': sha(query_path), 'query_encode_seconds': question_seconds,
        'query_cache': restored.snapshot(), 'additional_api_calls': 0,
        'scope': 'Same frozen node/edge text and IDs; new BGE-M3 vectors and FAISS only. Neo4j and source caches unchanged; no LLM memory extraction.'}
    atomic_json(args.output / 'manifest.json', manifest)
    print(json.dumps({'status': 'complete', 'namespaces': len(records),
        'unique_questions': len(ordered), 'dimension': dimension,
        'query_cache': str(query_path)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
