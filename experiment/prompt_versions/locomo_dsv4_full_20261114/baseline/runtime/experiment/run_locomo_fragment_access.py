"""Same-graph LOCOMO token comparison after removing implicit source retrieval."""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from experiment.run_locomo_explicit_expansion import read, write, sha, source_snapshot as repaired_source_snapshot
from experiment.run_locomo_explicit_expansion import code_identity as existing_identity

ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
SOURCE = ROOT / 'locomo_adaptation_20261107'
OUTPUT = ROOT / 'locomo_fragment_access_20261107'
PLAN = OUTPUT / 'plan.json'
OUTCOME = ROOT / 'locomo_fragment_access_outcome_20261107.json'
PROFILE = 'locomo_retrieved_fragments_v1_20261107'
ARMS = {'full': {}, 'without_expansion': {'QA_DISABLE_EXPANSION': 'true'},
        'without_abstraction': {'QA_MAX_LAYER': '2'}}
BEFORE = {'full': ROOT / 'locomo_explicit_expansion_20261107/explicit_full/qa_full/results.json',
    **{arm: ROOT / 'locomo_repaired_ablations_20261107' / ('repaired_qa_' + arm) / 'qa_full/results.json'
       for arm in ('without_expansion', 'without_abstraction', 'without_fragment')}}
TEST_LOG = ROOT / 'fragment_access_tests_20261107.log'
SUMMARY_KEY = 'locomo_fragment_access'
FULL_WINDOW = False
EXECUTION_FIXES = False
EVENT_GRAPHS = False
RECALL_BUDGET = False
ABSTRACTION_SOURCES = False
MODEL_FULL = False
REBUILT_MODELS = False
V4_MODELS = False
GRAPH_DEPTH = False
GRAPH_DEPTH_FOUR = False
GRAPH_NEIGHBOR_WINDOWS = False
FRAGMENT_DIVERSITY_SUBSET = False
FRAGMENT_BM25 = False
LAYER_CEILING = False
RECURSIVE_LAYER_QA = False
QA_MODEL = 'gpt-4.1-mini'
QA_MODELS_BY_ARM = {}
MODEL_OPTIONS_BY_ARM = {}
CACHE_ROOT = SOURCE / 'cache'
GRAPH_PREFIXES = {}


def configure_full_window():
    """Reuse the existing source validation, QA driver and accounting for one Full run."""
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, TEST_LOG, SUMMARY_KEY, FULL_WINDOW
    FULL_WINDOW = True
    previous = ROOT / 'locomo_fragment_access_20261107'
    OUTPUT = ROOT / 'locomo_fragment_window_20261107'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_fragment_window_outcome_20261107.json'
    PROFILE = 'locomo_all_reached_fragments_v1_20261107'
    ARMS = {'full': {}}
    BEFORE = {**BEFORE, **{arm: previous / arm / 'qa_full/results.json'
        for arm in ('full', 'without_expansion', 'without_abstraction')}}
    TEST_LOG = ROOT / 'fragment_window_tests_20261107.log'
    SUMMARY_KEY = 'locomo_fragment_window'


def configure_execution_fixes():
    """Fresh Full after quota, final-context and invalid-decision repairs."""
    configure_full_window()
    global OUTPUT, PLAN, OUTCOME, PROFILE, BEFORE, TEST_LOG, SUMMARY_KEY, EXECUTION_FIXES
    EXECUTION_FIXES = True
    BEFORE = {**BEFORE, 'full': ROOT / 'locomo_fragment_window_20261107/full/qa_full/results.json'}
    OUTPUT = ROOT / 'locomo_expansion_fixed_20261107'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_expansion_fixed_outcome_20261107.json'
    PROFILE = 'locomo_expansion_execution_fixed_v1_20261107'
    TEST_LOG = ROOT / 'expansion_execution_tests_20261107.log'
    SUMMARY_KEY = 'locomo_expansion_fixed'


def configure_event_graphs():
    configure_execution_fixes()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, EVENT_GRAPHS, CACHE_ROOT, GRAPH_PREFIXES
    EVENT_GRAPHS = True
    CACHE_ROOT = PROJECT / 'cache'
    GRAPH_PREFIXES = {'event_merge': 'locomo_ab_event_merge', 'event_current': 'locomo_ab_event_current'}
    ARMS = {name: {} for name in GRAPH_PREFIXES}
    OUTPUT = ROOT / 'locomo_event_graphs_full_20261107'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_event_graphs_full_outcome_20261107.json'
    PROFILE = 'locomo_historical_event_graphs_current_full_v1_20261107'
    legacy = PROJECT / 'experiment/results/locomo_ablations'
    BEFORE = {**BEFORE,
        'full': ROOT / 'locomo_expansion_fixed_20261107/full/qa_full/results.json',
        'event_merge': legacy / 'event_merge/qa_full/results.json',
        'event_current': legacy / 'event_grounded_current/qa_full/results.json'}
    SUMMARY_KEY = 'locomo_event_graphs_full'


def configure_recall_budget():
    """Contemporary full-vs-half seed budget comparison on the repaired graphs."""
    configure_execution_fixes()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, RECALL_BUDGET, TEST_LOG
    RECALL_BUDGET = True
    OUTPUT = ROOT / 'locomo_initial_budget_20261107'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_initial_budget_outcome_20261107.json'
    PROFILE = 'locomo_initial_seed_budget_v1_20261107'
    ARMS = {'full': {}, 'half_initial': {'QA_INITIAL_RECALL_SCALE': '0.5'}}
    reference = ROOT / 'locomo_expansion_fixed_20261107/full/qa_full/results.json'
    BEFORE = {**BEFORE, 'full': reference, 'half_initial': reference}
    SUMMARY_KEY = 'locomo_initial_budget'
    TEST_LOG = ROOT / 'initial_budget_tests_20261107.log'


def configure_abstraction_sources():
    """Current Full on matched historical Fragment/event abstraction builds."""
    configure_event_graphs()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, GRAPH_PREFIXES, ABSTRACTION_SOURCES
    ABSTRACTION_SOURCES = True
    GRAPH_PREFIXES = {'fragment_source': 'locomo_ab_fragment', 'event_current': 'locomo_ab_event_current'}
    ARMS = {arm: {} for arm in GRAPH_PREFIXES}
    OUTPUT = ROOT / 'locomo_abstraction_sources_full_20261107'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_abstraction_sources_full_outcome_20261107.json'
    PROFILE = 'locomo_abstraction_sources_current_full_v1_20261107'
    legacy = PROJECT / 'experiment/results/locomo_ablations'
    BEFORE = {**BEFORE,
        'full': ROOT / 'locomo_initial_budget_20261107/full/qa_full/results.json',
        'fragment_source': legacy / 'fragment/qa_full/results.json',
        'event_current_previous_full': ROOT / 'locomo_event_graphs_full_20261107/event_current/qa_full/results.json'}
    SUMMARY_KEY = 'locomo_abstraction_sources_full'
    TEST_LOG = ROOT / 'lme_structural_tests_20261107.log'


def configure_gpt5_full():
    """Model-only QA change on the latest matched Event-grounded graph run."""
    configure_abstraction_sources()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, MODEL_FULL, QA_MODEL
    MODEL_FULL = True
    QA_MODEL = 'gpt-5-mini'
    ARMS = {'event_current': {}}
    OUTPUT = ROOT / 'locomo_full_gpt5_mini_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_full_gpt5_mini_outcome_20261108.json'
    PROFILE = 'locomo_current_full_gpt5_mini_v1_20261108'
    reference = ROOT / 'locomo_abstraction_sources_full_20261107/event_current/qa_full/results.json'
    BEFORE = {**BEFORE, 'event_current': reference}
    SUMMARY_KEY = 'locomo_full_gpt5_mini_20261108'


def configure_rebuilt_models():
    """Model-only comparison on the repaired chronological/name-correct graphs."""
    configure_execution_fixes()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, REBUILT_MODELS
    global QA_MODELS_BY_ARM, MODEL_OPTIONS_BY_ARM
    REBUILT_MODELS = True
    OUTPUT = ROOT / 'locomo_rebuilt_model_comparison_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_rebuilt_model_comparison_outcome_20261108.json'
    PROFILE = 'locomo_rebuilt_current_full_models_v1_20261108'
    ARMS = {'deepseek_thinking': {}, 'gpt5_mini': {}}
    QA_MODELS_BY_ARM = {'deepseek_thinking': 'deepseek-v3.2', 'gpt5_mini': 'gpt-5-mini'}
    MODEL_OPTIONS_BY_ARM = {
        'deepseek_thinking': {'enable_thinking': True, 'max_tokens': 8192},
        'gpt5_mini': {'reasoning_effort': 'medium', 'max_completion_tokens': 8192}}
    reference = ROOT / 'locomo_initial_budget_20261107/full/qa_full/results.json'
    BEFORE = {'without_fragment': BEFORE['without_fragment'], **{arm: reference for arm in ARMS}}
    SUMMARY_KEY = 'locomo_rebuilt_model_comparison_20261108'
    TEST_LOG = ROOT / 'rebuilt_model_tests_20261108.log'


def configure_v4_models():
    """One independent Full run for each requested V4 model, on repaired graphs."""
    configure_rebuilt_models()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, V4_MODELS
    global QA_MODELS_BY_ARM, MODEL_OPTIONS_BY_ARM
    V4_MODELS = True
    OUTPUT = ROOT / 'locomo_v4_models_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_v4_models_outcome_20261108.json'
    PROFILE = 'locomo_rebuilt_current_full_v4_models_v1_20261108'
    ARMS = {'v4_flash': {}, 'v4_pro': {}}
    QA_MODELS_BY_ARM = {'v4_flash': 'deepseek-v4-flash', 'v4_pro': 'deepseek-v4-pro'}
    MODEL_OPTIONS_BY_ARM = {arm: {'thinking': {'type': 'enabled'},
        'reasoning_effort': 'high', 'max_tokens': 32768} for arm in ARMS}
    reference = ROOT / 'locomo_initial_budget_20261107/full/qa_full/results.json'
    BEFORE = {**BEFORE, **{arm: reference for arm in ARMS}}
    SUMMARY_KEY = 'locomo_v4_models_20261108'
    TEST_LOG = ROOT / 'v4_model_tests_20261108.log'


def qa_model_for(arm):
    return QA_MODELS_BY_ARM.get(arm, QA_MODEL)


def configure_graph_depth():
    """Isolate the radius of each query, keeping the two-query Full budget."""
    configure_execution_fixes()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, GRAPH_DEPTH
    GRAPH_DEPTH = True
    OUTPUT = ROOT / 'locomo_expansion_depth_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_expansion_depth_outcome_20261108.json'
    PROFILE = 'locomo_current_full_graph_radius_v1_20261108'
    ARMS = {'depth_2': {}, 'depth_1': {'QA_GRAPH_EXPANSION_DEPTH': '1'},
            'depth_3': {'QA_GRAPH_EXPANSION_DEPTH': '3'}}
    reference = ROOT / 'locomo_initial_budget_20261107/full/qa_full/results.json'
    BEFORE = {'without_fragment': BEFORE['without_fragment'], **{arm: reference for arm in ARMS}}
    SUMMARY_KEY = 'locomo_expansion_depth_20261108'
    TEST_LOG = ROOT / 'graph_depth_tests_20261108.log'


def configure_graph_depth_four():
    """One fresh radius-four arm; keep the completed 1/2/3-hop artifacts immutable."""
    configure_graph_depth()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, GRAPH_DEPTH_FOUR
    GRAPH_DEPTH_FOUR = True
    prior = OUTPUT
    OUTPUT = ROOT / 'locomo_expansion_depth4_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_expansion_depth4_outcome_20261108.json'
    PROFILE = 'locomo_current_full_graph_radius4_v1_20261108'
    ARMS = {'depth_4': {'QA_GRAPH_EXPANSION_DEPTH': '4'}}
    BEFORE = {'without_fragment': BEFORE['without_fragment'],
        'depth_4': prior / 'depth_2/qa_full/results.json',
        'depth_3_reference': prior / 'depth_3/qa_full/results.json'}
    SUMMARY_KEY = 'locomo_expansion_depth4_20261108'
    TEST_LOG = ROOT / 'graph_depth4_tests_20261108.log'


def depth_control_path():
    if LAYER_CEILING:
        return BEFORE['layer3_only_2']
    if FRAGMENT_BM25:
        return BEFORE['bm25_2']
    return BEFORE['depth_4'] if GRAPH_DEPTH_FOUR else qa_path('depth_2')


def configure_neighbor_windows():
    """All reachable neighbors, then question-conditioned intact-node budgeting."""
    configure_graph_depth()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, GRAPH_NEIGHBOR_WINDOWS
    GRAPH_NEIGHBOR_WINDOWS = True
    OUTPUT = ROOT / 'locomo_neighbor_windows_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_neighbor_windows_outcome_20261108.json'
    PROFILE = 'locomo_all_neighbors_structured_window_v1_20261108'
    ARMS = {f'window_{depth}': {'QA_GRAPH_EXPANSION_DEPTH': str(depth),
        'QA_GRAPH_EXPANSION_LIMIT': '0', 'QA_EXPANDED_NODE_TOKEN_BUDGET': '8000'} for depth in (3, 4)}
    BEFORE = {'without_fragment': BEFORE['without_fragment'],
        'window_3': ROOT / 'locomo_expansion_depth_20261108/depth_3/qa_full/results.json',
        'window_4': ROOT / 'locomo_expansion_depth4_20261108/depth_4/qa_full/results.json'}
    SUMMARY_KEY = 'locomo_neighbor_windows_20261108'
    TEST_LOG = ROOT / 'neighbor_window_tests_20261108.log'


def configure_fragment_diversity():
    """A fixed previously-expanded subset, fresh controls and one removed source cap."""
    configure_neighbor_windows()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, FRAGMENT_DIVERSITY_SUBSET
    FRAGMENT_DIVERSITY_SUBSET = True
    OUTPUT = ROOT / 'locomo_fragment_diversity_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_fragment_diversity_outcome_20261108.json'
    PROFILE = 'locomo_fragment_source_cap_expanded_subset_v1_20261108'
    ARMS = {f'{mode}_{depth}': {'QA_GRAPH_EXPANSION_DEPTH': str(depth),
        'QA_GRAPH_EXPANSION_LIMIT': '0', 'QA_EXPANDED_NODE_TOKEN_BUDGET': '8000',
        **({'QA_FRAGMENT_MAX_FRAGMENTS': '0'} if mode == 'nolimit' else {})}
        for depth in (3,4) for mode in ('limit12','nolimit')}
    BEFORE = {'without_fragment': BEFORE['without_fragment'],
        **{arm: OUTPUT / f'references/prior_{arm[-1]}/qa_full/results.json' for arm in ARMS}}
    SUMMARY_KEY = 'locomo_fragment_diversity_20261108'
    TEST_LOG = ROOT / 'fragment_diversity_tests_20261108.log'


def configure_fragment_bm25():
    """One full default-radius run with ordinary BM25 Fragment-block scoring."""
    configure_graph_depth()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, FRAGMENT_BM25
    FRAGMENT_BM25 = True
    OUTPUT = ROOT / 'locomo_fragment_bm25_20261108'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_fragment_bm25_outcome_20261108.json'
    PROFILE = 'locomo_current_full_fragment_bm25_v1_20261108'
    ARMS = {'bm25_2': {'QA_FRAGMENT_RANKER': 'bm25'}}
    BEFORE = {'without_fragment': BEFORE['without_fragment'],
        'bm25_2': ROOT / 'locomo_expansion_depth_20261108/depth_2/qa_full/results.json'}
    SUMMARY_KEY = 'locomo_fragment_bm25_20261108'
    TEST_LOG = ROOT / 'fragment_bm25_tests_20261108.log'


def expected_questions():
    return read(OUTPUT / 'selection.json')['total'] if FRAGMENT_DIVERSITY_SUBSET else 1540


def configure_layer_ceiling():
    """One current Full run with Layer0..3 QA-visible, original build retained."""
    configure_graph_depth()
    global OUTPUT, PLAN, OUTCOME, PROFILE, ARMS, BEFORE, SUMMARY_KEY, TEST_LOG, LAYER_CEILING
    LAYER_CEILING = True
    OUTPUT = ROOT / 'locomo_layer_ceiling_20261109'
    PLAN = OUTPUT / 'plan.json'
    OUTCOME = ROOT / 'locomo_layer_ceiling_outcome_20261109.json'
    PROFILE = 'locomo_current_full_layer_le3_v1_20261109'
    ARMS = {'layer3_only_2': {'QA_MAX_LAYER': '3'}}
    BEFORE = {'without_fragment': BEFORE['without_fragment'],
        'layer3_only_2': ROOT / 'locomo_expansion_depth_20261108/depth_2/qa_full/results.json'}
    SUMMARY_KEY = 'locomo_layer_ceiling_20261109'
    TEST_LOG = ROOT / 'layer_ceiling_tests_20261109.log'


def expected_namespaces():
    indices = ([int(k) for k,v in read(OUTPUT / 'selection.json')['source_indices_by_conversation'].items() if v]
               if FRAGMENT_DIVERSITY_SUBSET else range(10))
    prefix='locomo_recursive_patterns_t30_20261109' if RECURSIVE_LAYER_QA else 'locomo_adapt_fixed_20261107'
    return {f'{prefix}_{i}' for i in indices}


def configure_recursive_layer_qa():
    """Contemporary Full/Layer≤3/Layer≤2 on the new recursive-pattern graphs."""
    configure_graph_depth()
    global SOURCE,CACHE_ROOT,OUTPUT,PLAN,OUTCOME,PROFILE,ARMS,BEFORE,SUMMARY_KEY,TEST_LOG,RECURSIVE_LAYER_QA,GRAPH_PREFIXES
    RECURSIVE_LAYER_QA=True
    SOURCE=ROOT/'locomo_recursive_patterns_threshold30_20261109';CACHE_ROOT=SOURCE/'cache'
    OUTPUT=ROOT/'locomo_recursive_layer_qa_20261109';PLAN=OUTPUT/'plan.json'
    OUTCOME=ROOT/'locomo_recursive_layer_qa_outcome_20261109.json'
    PROFILE='locomo_recursive_patterns_current_full_layer_qa_v1_20261109'
    ARMS={'full_2':{},'layer3_only_2':{'QA_MAX_LAYER':'3'},'without_abstraction_2':{'QA_MAX_LAYER':'2'}}
    GRAPH_PREFIXES={arm:'locomo_recursive_patterns_t30_20261109' for arm in ARMS}
    BEFORE={'full_2':ROOT/'locomo_expansion_depth_20261108/depth_2/qa_full/results.json'}
    SUMMARY_KEY='locomo_recursive_layer_qa_20261109';TEST_LOG=ROOT/'recursive_layer_qa_tests_20261109.log'
    from experiment import run_locomo_adapted as builder
    builder.configure_threshold_build(30,recursive_patterns=True)


def recursive_layer_source_snapshot():
    """Verify the completed build using its own frozen manifest and raw audit."""
    from experiment import run_locomo_adapted as builder
    from experiment.run_longmemeval import CACHE_FILES,connect_neo4j,graph_counts
    from config import Config
    builder.assert_frozen();client=connect_neo4j(Config());files={};manifests={};counts={};layers={};audits=[]
    try:
        for i in range(10):
            if not builder.valid_build(i,client):raise RuntimeError(f'Recursive build failed validation: {i}')
            ns=f'locomo_recursive_patterns_t30_20261109_{i}';folder=CACHE_ROOT/ns
            files.update({str(folder/name):sha(folder/name) for name in CACHE_FILES})
            manifest=SOURCE/'build_manifests'/f'conv_{i}.json';manifests[str(manifest)]=sha(manifest)
            counts[ns]=graph_counts(client,ns);cache=read(folder/'cache.json')
            layers[ns]=dict(Counter(str(n['layer']) for n in cache['nodes'].values()));audits.append(builder.raw_audit(i))
        relationships=client.execute_read('MATCH(a)-[r]->(b) WHERE a.namespace IN $names RETURN a.namespace AS namespace,type(r) AS relationship,count(r) AS count ORDER BY namespace,relationship',{'names':sorted(counts)})
    finally:client.close()
    return {'cache_sha256':files,'source_manifests_sha256':manifests,'graph_counts':counts,'cached_layers':layers,
            'relationships':relationships,'raw_audits':audits,'dataset_sha256':sha(PROJECT/'locomo/data/locomo10.json'),
            'build_plan_sha256':sha(SOURCE/'plan.json'),'build_outcome_sha256':sha(ROOT/'locomo_recursive_patterns_threshold30_outcome_20261109.json')}


def source_snapshot():
    if RECURSIVE_LAYER_QA:return recursive_layer_source_snapshot()
    protected = repaired_source_snapshot()
    if not EVENT_GRAPHS:
        return protected
    import faiss
    import numpy as np
    from config import Config
    from experiment.run_longmemeval import CACHE_FILES, connect_neo4j
    legacy = PROJECT / 'experiment/results/locomo_ablations'
    audit_path = legacy / 'audit/event_merge_decisions.json'
    operation_audit = read(audit_path)
    builds, files, cached_layers, indices, updates = {}, {}, {}, {}, []
    raw_fragments, build_options = {}, {}
    for arm, prefix in GRAPH_PREFIXES.items():
        for index in range(10):
            namespace = f'{prefix}_{index}'; directory = CACHE_ROOT / namespace
            variant = 'fragment' if arm == 'fragment_source' else 'event_merge' if arm == 'event_merge' else 'event_grounded_current'
            path = legacy / variant / 'build' / f'conv_{index}.json'
            build = read(path); cache = read(directory / 'cache.json')
            if build['status'] != 'complete' or build['namespace'] != namespace:
                raise RuntimeError(f'Historical build identity mismatch: {namespace}')
            if ABSTRACTION_SOURCES:
                expected = 'fragment' if arm == 'fragment_source' else 'event'
                if (build['abstraction_source'] != expected or build['memory_integration_enabled'] is not True
                        or build.get('event_update_merge_enabled', False)):
                    raise RuntimeError(f'Historical abstraction configuration mismatch: {namespace}')
                build_options[namespace] = {key: build.get(key) for key in
                    ('abstraction_source', 'memory_integration_enabled', 'event_update_merge_enabled', 'model')}
                raw_fragments.setdefault(arm, {})[index] = {node['id']: (node['content'], node.get('conversation_time'))
                    for node in cache['nodes'].values() if node.get('layer') == 0}
            elif build['event_update_merge_enabled'] != (arm == 'event_merge'):
                raise RuntimeError(f'Historical EVENT merge configuration mismatch: {namespace}')
            layers = Counter(str(n.get('layer')) for n in cache['nodes'].values())
            if (layers['0'] != build['build_result']['total_fragments'] or
                    len(cache['nodes']) != cache['metadata']['total_nodes']):
                raise RuntimeError(f'Historical cache/build counts differ: {namespace}')
            cached_layers[namespace] = dict(layers)
            files.update({str(directory / name): sha(directory / name) for name in CACHE_FILES})
            builds[str(path)] = sha(path)
            idx = faiss.read_index(str(directory / 'faiss_index.bin'))
            array = np.load(directory / 'embeddings.npy', mmap_mode='r')
            if idx.ntotal != array.shape[0] or idx.d != array.shape[1]:
                raise RuntimeError(f'Historical FAISS/embedding mismatch: {namespace}')
            indices[namespace] = {'vectors': int(idx.ntotal), 'dimension': int(idx.d)}
            if arm == 'event_merge':
                updates.extend({**u, '_cache_namespace': namespace} for u in build['event_merge_decisions'])
    client = connect_neo4j(Config())
    try:
        layers = client.execute_read('MATCH (n) WHERE n.namespace IN $namespaces '
            'RETURN n.namespace AS namespace, n.layer AS layer, count(n) AS count ORDER BY namespace, layer',
            {'namespaces': sorted(cached_layers)})
        live = {name: {} for name in cached_layers}
        for row in layers:
            live[row['namespace']][str(row['layer'])] = row['count']
        if live != cached_layers:
            raise RuntimeError('Historical Neo4j/cache layer counts differ')
        relationships = client.execute_read('MATCH (a)-[r]->(b) WHERE a.namespace IN $namespaces '
            'RETURN a.namespace AS namespace, type(r) AS relationship, count(r) AS count '
            'ORDER BY namespace, relationship', {'namespaces': sorted(cached_layers)})
    finally:
        client.close()
    if ABSTRACTION_SOURCES:
        comparisons = [{'conversation': i,
            'fragment_source_count': len(raw_fragments['fragment_source'][i]),
            'event_source_count': len(raw_fragments['event_current'][i]),
            'identical_fragment_ids_text_dates': raw_fragments['fragment_source'][i] == raw_fragments['event_current'][i]}
            for i in range(10)]
        return {'protected_graphs': protected, 'historical_cache_sha256': files,
            'historical_build_sha256': builds, 'historical_graph_layers': layers,
            'historical_relationships': relationships, 'indices': indices,
            'build_options': build_options, 'raw_fragment_comparison': comparisons}
    fields = ['_cache_namespace', 'existing_event_id', 'fragment_id', 'previous_content', 'updated_content']
    key = lambda row: tuple(str(row.get(k, '')) for k in fields)
    if Counter(map(key, updates)) != Counter(map(key, operation_audit['decisions'])):
        raise RuntimeError('105-update audit refers to a different historical graph build')
    return {'protected_graphs': protected, 'historical_cache_sha256': files, 'historical_build_sha256': builds,
        'historical_graph_layers': layers, 'historical_relationships': relationships, 'indices': indices,
        'event_merge_audit_sha256': sha(audit_path), 'same_graph_as_1238_and_52_error_audit': True,
        'merge_updates': len(updates), 'update_judgments': operation_audit['judgment_counts']}


def code_identity():
    return {**existing_identity(), **{p: sha(PROJECT / p) for p in (
        'experiment/run_locomo_fragment_access.py', 'experiment/run_longmemeval.py',
        'core/infrastructure/neo4j_vector_search.py', 'core/infrastructure/llm.py',
        'core/infrastructure/usage_ledger.py',
        'experiment/analyze_locomo_ablation.py', 'experiment/run_strategy_sweep.py')}}


def flags(arm):
    from experiment.run_locomo_ablation import VARIANTS
    return {**VARIANTS['adapted_rebuilt_blocks']['qa'], **ARMS[arm]}


def qa_path(arm):
    return OUTPUT / arm / 'qa_full/results.json'


def frozen():
    plan = read(PLAN)
    if (code_identity() not in [plan['code_sha256']] + plan.get('accepted_execution_code_sha256', [])
            or plan['source'] != source_snapshot()
            or plan['qa_options'] != {arm: flags(arm) for arm in ARMS}
            or (REBUILT_MODELS and (plan['qa_models_by_arm'] != QA_MODELS_BY_ARM
                or plan['model_options_by_arm'] != MODEL_OPTIONS_BY_ARM))
            or any(sha(path) != plan['before_sha256'][arm] for arm, path in BEFORE.items())):
        raise RuntimeError('Registered QA code, source, baseline or settings changed')
    if V4_MODELS and (sha(OUTPUT / 'model_probe.json') != plan['model_probe_sha256'] or
            sha(OUTPUT / 'smoke_summary.json') != plan['smoke_summary_sha256'] or
            any(sha(PROJECT / p) != digest for p, digest in plan['auxiliary_code_sha256'].items())):
        raise RuntimeError('Registered V4 probe or usage accounting code changed')
    if GRAPH_DEPTH and sha(OUTPUT / 'graph_probe.json') != plan['graph_probe_sha256']:
        raise RuntimeError('Registered graph-radius probe changed')
    if (GRAPH_DEPTH_FOUR or GRAPH_NEIGHBOR_WINDOWS or FRAGMENT_BM25 or LAYER_CEILING) and any(
            sha(Path(p)) != digest for p, digest in plan['reference_artifacts_sha256'].items()):
        raise RuntimeError('Completed depth-reference artifacts changed')
    if GRAPH_NEIGHBOR_WINDOWS and sha(OUTPUT / 'node_window_probe.json') != plan['node_window_probe_sha256']:
        raise RuntimeError('Registered real-cache node-window preflight changed')
    if FRAGMENT_DIVERSITY_SUBSET and any(sha(OUTPUT / name) != digest
            for name,digest in plan['subset_artifacts_sha256'].items()):
        raise RuntimeError('Frozen subset, position mapping or source-cap replay changed')
    if FRAGMENT_BM25 and sha(OUTPUT / 'bm25_probe.json') != plan['bm25_probe_sha256']:
        raise RuntimeError('Registered BM25 real-source preflight changed')
    if LAYER_CEILING and sha(OUTPUT/'layer_ceiling_probe.json') != plan['layer_ceiling_probe_sha256']:
        raise RuntimeError('Registered layer mask preflight changed')
    if RECURSIVE_LAYER_QA and sha(OUTPUT/'recursive_mask_probe.json') != plan['recursive_mask_probe_sha256']:
        raise RuntimeError('Registered recursive source mask preflight changed')
    return plan


def audit(data, arm):
    from experiment.run_locomo_repaired_ablations import audit_data
    result = audit_data(data, 'full_repeat' if arm == 'full' or EVENT_GRAPHS or RECALL_BUDGET or REBUILT_MODELS or GRAPH_DEPTH else arm,
                        expected_options=flags(arm), expected_removed_nodes=(
                            read(OUTPUT/'recursive_mask_probe.json')['arms'][arm]['removed_nodes_total'] if RECURSIVE_LAYER_QA else
                            read(OUTPUT/'layer_ceiling_probe.json')['removed_nodes_total'] if LAYER_CEILING else None))
    if RECURSIVE_LAYER_QA:
        probe=read(OUTPUT/'recursive_mask_probe.json')['arms'][arm]['by_conversation']
        for c in data['conversation_results']:
            expected=probe[str(c['conversation_idx'])]
            if c['result']['ablation_view']!={'removed_nodes':len(expected['removed_node_ids']),'removed_edges':len(expected['removed_edge_ids'])}:
                raise ValueError('Recursive layer arm removed the wrong nodes/incident edges')
    if LAYER_CEILING:
        probe=read(OUTPUT/'layer_ceiling_probe.json')
        for c in data['conversation_results']:
            expected=probe['by_conversation'][str(c['conversation_idx'])]
            if c['result']['ablation_view']!={'removed_nodes':len(expected['removed_node_ids']), 'removed_edges':len(expected['removed_edge_ids'])}:
                raise ValueError('Layer ceiling did not remove exactly the intended nodes and incident edges')
    if REBUILT_MODELS or GRAPH_DEPTH:
        if {c['result']['namespace'] for c in data['conversation_results']} != expected_namespaces():
            raise ValueError('Model comparison did not use the repaired rebuilt graphs')
        for conversation in data['conversation_results']:
            meta = conversation['result']['model_response_metadata'][qa_model_for(arm)]
            calls = conversation['result']['usage_stats']['by_model'][qa_model_for(arm)]['calls']
            if meta['calls'] != calls:
                raise ValueError('Response-mode metadata does not cover every successful QA call')
            if (arm == 'deepseek_thinking' or V4_MODELS) and (not meta['with_reasoning_content'] or
                    meta['requested_thinking_modes'] != {'enabled': calls}):
                raise ValueError('DeepSeek thinking requests or observed response metadata are inconsistent')
    lookups = expanded = fragment_rounds = more_than_two = reached_fragments = 0
    first_fragment_counts, stop_reasons = Counter(), Counter()
    execution = Counter()
    initial = Counter(); initial_layers = Counter(); initial_histogram = Counter()
    depth_calls = depth_saturated = 0
    depth_hops, depth_layers = Counter(), Counter()
    window_checks = Counter()
    source_counts = read(PLAN)['source']['graph_counts'] if GRAPH_NEIGHBOR_WINDOWS else {}
    for conversation in data['conversation_results']:
        for row in conversation['result']['results']:
            stats = row['stats']
            ceiling=int(flags(arm).get('QA_MAX_LAYER','0')) if RECURSIVE_LAYER_QA else 3 if LAYER_CEILING else 0
            if ceiling:
                if any(int(k)>ceiling and n for k,n in stats['evidence_nodes_by_layer'].items()):
                    raise ValueError('Layer4+ entered the answer context')
                if any(ids and int(k[5:])>ceiling for k,ids in stats['initial_recall']['candidate_ids_by_layer'].items()):
                    raise ValueError('Layer4+ entered the initial candidate pool')
                if any(n['layer']>ceiling for t in stats['graph_expansion_trace'] for n in t['returned_nodes']):
                    raise ValueError('Layer4+ entered the expanded pool')
            if FRAGMENT_BM25:
                for t in stats['evidence_selection_trace']:
                    selection = t['selection']; ranking = selection.get('ranking', {})
                    if (ranking.get('name') != 'bm25' or ranking.get('k1') != 1.2 or ranking.get('b') != 0.75
                            or ranking.get('length_unit') != 'preprocessed_word_terms' or ranking.get('extra_bonuses') is not False
                            or selection['policy']['max_fragments'] != 12 or selection['policy']['max_blocks'] != 64
                            or selection['policy']['blocks_per_fragment'] != 8):
                        raise ValueError('BM25 Fragment ranker, parameters or window budgets differ')
            if FRAGMENT_DIVERSITY_SUBSET:
                cap = 0 if arm.startswith('nolimit_') else 12
                for t in stats['evidence_selection_trace']:
                    policy=t['selection']['policy']
                    if (policy['max_fragments'] != cap or policy['max_blocks'] != 64
                            or policy['blocks_per_fragment'] != 8 or policy['token_budget'] != 8000):
                        raise ValueError('Fragment source-cap experiment changed another evidence budget')
            if GRAPH_DEPTH:
                depth = int(arm[-1])
                traces = stats['graph_expansion_trace']
                executed_seeds = [t['executed_seeds'] for t in stats['retrieval_trace'] if t['executed_seeds']]
                if (stats['graph_expansion_depth'] != depth or stats['max_expansion_rounds'] != 2
                        or len(traces) != stats['expansion_calls'] or len(traces) != len(executed_seeds)):
                    raise ValueError('Graph radius and expansion-round budgets were confused')
                for i, trace in enumerate(traces):
                    expected_limit = source_counts[conversation['result']['namespace']]['nodes'] if GRAPH_NEIGHBOR_WINDOWS else 50
                    if (trace['query_depth'] != depth or trace['neighbor_limit'] != expected_limit
                            or trace['seed_ids'] != executed_seeds[i] or trace['query_seconds'] < 0):
                        raise ValueError('Actual graph query differs from the frozen depth arm')
                    neighbors = []
                    seen = set(trace['seen_before_ids']); seeds = set(trace['seed_ids'])
                    for node in trace['returned_nodes']:
                        hop = node['hops']
                        if not isinstance(hop, int) or not 0 <= hop <= depth:
                            raise ValueError('Graph returned an invalid or unrecorded distance')
                        if node['is_seed'] != (node['id'] in seeds) or node['was_in_evidence'] != (node['id'] in seen):
                            raise ValueError('Graph seed/evidence identity trace is inconsistent')
                        if node['is_seed'] != (hop == 0):
                            raise ValueError('Seed hydration was mixed with neighboring endpoints')
                        if hop:
                            neighbors.append(node)
                            if node['id'] in seen:
                                raise ValueError('Seen endpoints consumed the new-neighbor budget')
                        depth_hops[str(hop)] += 1; depth_layers[str(node['layer'])] += 1
                    if (len(neighbors) > expected_limit or len({n['id'] for n in trace['returned_nodes']}) != len(trace['returned_nodes'])
                            or neighbors != sorted(neighbors, key=lambda n: (n['hops'], n['id']))):
                        raise ValueError('Graph neighbor count, deduplication or ordering changed')
                    depth_calls += 1; depth_saturated += len(neighbors) == expected_limit
                    if GRAPH_NEIGHBOR_WINDOWS and trace['neighbor_policy'] != 'all_namespace':
                        raise ValueError('The window arm retained a capped graph candidate pool')
            if GRAPH_NEIGHBOR_WINDOWS:
                if stats['graph_expansion_limit'] != 0 or stats['expanded_node_token_budget'] != 8000:
                    raise ValueError('Graph candidate policy or node budget changed')
                initial_nodes = {nid: int(layer[5:]) for layer, ids in stats['initial_recall']['retained_ids_by_layer'].items() for nid in ids}
                pinned = {nid for nid, layer in initial_nodes.items() if layer >= 1}
                if bool(stats['node_window_trace']) != bool(stats['expansion_calls']):
                    raise ValueError('Node window did not execute exactly in the post-expansion branch')
                for selection in stats['node_window_trace']:
                    pool = dict(initial_nodes)
                    for query in stats['graph_expansion_trace'][:selection['after_expansion_calls']]:
                        pool.update({n['id']: n['layer'] for n in query['returned_nodes']})
                    candidates = {nid for nid, layer in pool.items() if layer >= 1 and nid not in pinned}
                    selected = set(selection['selected_expanded_ids']); omitted = set(selection['omitted_expanded_ids'])
                    if (selection['policy'] != 'whole_node_question_window' or selection['additional_token_budget'] != 8000
                            or selection['selected_expanded_tokens'] > 8000 or selection['extra_llm_calls']
                            or set(selection['pinned_initial_ids']) != pinned or set(selection['candidate_expanded_ids']) != candidates
                            or selected & omitted or selected | omitted != candidates
                            or not selection['whole_text_and_metadata_preserved']):
                        raise ValueError('Structured evidence selection lost pinned nodes, candidates, integrity or budget')
                    window_checks['contexts_checked'] += 1
                    window_checks['omitted_candidates'] += len(omitted)
                    window_checks['selected_candidates'] += len(selected)
            if RECALL_BUDGET:
                trace = stats['initial_recall']; scale = float(flags(arm).get('QA_INITIAL_RECALL_SCALE', '1'))
                expected = [2, 10, 20, 5, 3] if scale == 1 else [1, 5, 10, 3, 1]
                if trace['scale'] != scale or trace['candidate_pool_policy'] != 'unchanged_baseline_vector_search':
                    raise ValueError('Initial recall scale or candidate search policy changed')
                for key, ids in trace['retained_ids_by_layer'].items():
                    layer = int(key[5:]); cap = expected[layer]
                    if trace['limits'][key] != cap or ids != trace['candidate_ids_by_layer'][key][:cap]:
                        raise ValueError('Initial evidence is not the configured ranked prefix')
                    initial_layers[str(layer)] += len(ids)
                if stats['recalled_nodes'] != trace['retained_nodes']:
                    raise ValueError('Initial seed trace differs from the actual QA nodes')
                initial['candidate_nodes'] += trace['candidate_nodes']
                initial['retained_nodes'] += trace['retained_nodes']
                initial_histogram[trace['retained_nodes']] += 1
                preview = stats['initial_navigation']['discarded_seed_ids_in_preview']
                initial['questions_with_discarded_seed_preview'] += bool(preview)
                initial['discarded_seed_previews'] += len(preview)
            if stats.get('fragment_access_policy') != 'retrieved_only':
                raise ValueError('Output used automatic source retrieval')
            lookups += stats['source_fragment_lookup_calls']
            if stats['source_fragment_lookup_calls']:
                raise ValueError('Automatic source lookup ran')
            for trace in stats['fragment_access_trace']:
                if trace['retrieved_fragment_ids'] != trace['context_fragment_ids']:
                    raise ValueError('Original evidence includes an unretrieved Fragment')
            first = stats['evidence_selection_trace'][0]['selection']
            first_fragment_counts[first['available_fragments']] += 1
            if RECALL_BUDGET:
                initial['first_raw_tokens'] += first['selected_tokens']
                initial['first_raw_blocks'] += first['selected_blocks']
                initial['first_raw_fragments'] += first['selected_fragments']
            if not 0 <= first['available_fragments'] <= 2 or first['selected_blocks'] > 16:
                raise ValueError('Initial evidence exceeded its two directly recalled Fragments')
            executed = 0
            for plan in stats['retrieval_trace']:
                seeds = plan['executed_seeds']
                if seeds:
                    if (plan['need_more_evidence'] is not True or
                            not set(seeds).issubset(plan['expansion_seeds'])):
                        raise ValueError('Expansion lacked an explicit model request')
                    executed += 1
            if executed != stats['expansion_calls']:
                raise ValueError('Unrecorded graph expansion ran')
            if EXECUTION_FIXES:
                repairs = stats.get('retrieval_plan_repair_calls', 0)
                if repairs != sum(bool(t.get('repair')) for t in stats['retrieval_trace']):
                    raise ValueError('Retrieval correction count differs from the actual merged calls')
                execution['repair_calls'] += repairs
                execution['questions_with_repair'] += bool(repairs)
                execution['four_call_questions'] += stats['fused_llm_calls'] == 4
                for trace in stats['retrieval_trace']:
                    remaining = trace.get('remaining_expansions')
                    if not isinstance(remaining, int) or not 0 <= remaining <= 2:
                        raise ValueError('Missing graph budget at the model decision')
                    eligible = (trace['need_more_evidence'] is True and trace['expansion_seeds']
                                and remaining > 0 and not trace.get('needs_repair'))
                    if eligible and not trace['executed_seeds']:
                        raise ValueError('A legal, affordable expansion request was dropped')
                    if trace['executed_seeds'] and remaining == 0:
                        raise ValueError('Graph expansion exceeded the model-visible budget')
                    execution['eligible_requests'] += bool(eligible)
                    execution['executed_requests'] += bool(trace['executed_seeds'])
                    if trace.get('needs_repair') and remaining:
                        execution['invalid_decisions_with_budget'] += 1
                    if trace.get('repair'):
                        execution['corrections_accepted'] += not trace.get('needs_repair')
                        execution['corrected_requests_executed'] += bool(trace['executed_seeds'])
            if FULL_WINDOW:
                if (stats.get('expanded_fragment_top_k') != 0 or
                        len(stats['expanded_fragment_trace']) != stats['expansion_calls']):
                    raise ValueError('Full did not use the complete reached-Fragment candidate pool')
                for trace in stats['expanded_fragment_trace']:
                    if (trace['policy'] != 'window_budget' or trace['top_k'] != 0 or
                            trace['graph_fragment_ids'] != trace['admitted_fragment_ids']):
                        raise ValueError('A graph-reached Fragment was pruned before block selection')
                    fragment_rounds += 1
                    more_than_two += len(trace['graph_fragment_ids']) > 2
                    reached_fragments += len(trace['graph_fragment_ids'])
            expanded += bool(executed)
            stop_reasons[stats['stop_reason']] += 1
    return {**result, 'source_fragment_lookup_calls': lookups, 'retrieved_fragment_only': True,
        'initial_fragment_counts': dict(first_fragment_counts), 'expanded_questions': expanded,
        'explicit_requests_only': True, 'stop_reasons': dict(stop_reasons),
        **({'fragment_pool': {'rounds_checked': fragment_rounds, 'rounds_over_two': more_than_two,
            'newly_reached_fragments': reached_fragments, 'pre_window_fragments_dropped': 0}}
           if FULL_WINDOW else {}),
        **({'execution': dict(execution)} if EXECUTION_FIXES else {}),
        **({'graph_depth': {'depth': int(arm[-1]), 'queries_checked': depth_calls,
            'queries_at_neighbor_cap': depth_saturated, 'returned_by_distance': dict(depth_hops),
            'returned_by_layer': dict(depth_layers)}} if GRAPH_DEPTH else {}),
        **({'node_windows': dict(window_checks)} if GRAPH_NEIGHBOR_WINDOWS else {}),
        **({'initial_budget': {**dict(initial), 'retained_by_layer': dict(initial_layers),
            'retained_count_distribution': dict(initial_histogram),
            'mean_candidate_nodes': initial['candidate_nodes'] / 1540,
            'mean_retained_nodes': initial['retained_nodes'] / 1540}} if RECALL_BUDGET else {})}


def valid(arm):
    try:
        data = read(qa_path(arm))
        if (data['status'] != 'complete' or data['overall_summary']['total_evaluated'] != expected_questions()
                or data['overall_summary']['errors'] or data['fragment_access_profile'] != PROFILE
                or data['arm'] != arm or data['code_sha256'] not in (
                    [read(PLAN)['code_sha256']] + read(PLAN).get('accepted_execution_code_sha256', []))
                or data['model'] != qa_model_for(arm) or data['judge_model'] != 'gpt-4o-mini'
                or (REBUILT_MODELS and data.get('qa_model_options') != MODEL_OPTIONS_BY_ARM[arm])):
            return False
        return audit(data, arm)['calls']['questions_checked'] == expected_questions()
    except (OSError, KeyError, ValueError, TypeError):
        return False


def token_summary(summary, qa_model='gpt-4.1-mini'):
    model = summary['usage']['by_model'].get(qa_model, {})
    input_tokens, output_tokens = model.get('input_tokens', 0), model.get('output_tokens', 0)
    return {'calls': model.get('calls', 0), 'input_tokens': input_tokens,
        'output_tokens': output_tokens, 'total_tokens': input_tokens + output_tokens,
        'tokens_per_question': (input_tokens + output_tokens) / summary['questions'] if summary['questions'] else None,
        'ledger_complete': summary['usage_available'], 'scope': 'QA provider usage only; excludes Judge and embedding'}


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        frozen(); return
    if '\nOK\n' not in TEST_LOG.read_text():
        raise RuntimeError('Offline regressions have not passed')
    write(PLAN, {'profile': PROFILE, 'created_at': datetime.now().isoformat(), 'expected_per_arm': expected_questions(),
        'arms': list(ARMS), 'qa_parallel': 50, 'models': {'qa': QA_MODEL, 'judge': 'gpt-4o-mini'},
        'qa_options': {arm: flags(arm) for arm in ARMS}, 'code_sha256': code_identity(),
        'source': source_snapshot(), 'before': {arm: str(path) for arm, path in BEFORE.items()},
        'before_sha256': {arm: sha(path) for arm, path in BEFORE.items()},
        'tests': {'log': str(TEST_LOG), 'sha256': sha(TEST_LOG), 'offline': True},
        'changes': ['Disable automatic node-to-source-Fragment lookup by default',
            'Keep directly recalled and explicitly expanded Fragment nodes as raw evidence',
            'Rank the graph-reached Fragment candidates, replacing the global top-2 lookup',
            'Stamp the access policy; reject resuming historical automatic-source outputs'],
        'controlled': 'Same 10 repaired graphs, 2/10/20/5 recall, evidence window budgets, prompts, QA and Judge models. No build, gold or category routing. Full keeps explicit model-authorized expansion.',
        'interpretation': 'Full comparison includes both source-access repairs. Initial-only executes no graph expansion, so only automatic reverse lookup affects its inference evidence. Historical no-abstraction also predates the explicit-request executor repair; use the new Full for its component comparison.',
        'resume_policy': 'Fresh separate outputs; keep CORRECT and WRONG only within this frozen arm.'})
    if FULL_WINDOW:
        plan = read(PLAN)
        plan.update(changes=['Remove pre-window top-2 pruning of graph-reached Fragment candidates',
            'Deduplicate and admit all reached Fragment candidates to the existing block selector',
            'Keep the 8000-token / 12-Fragment / 64-block / 8-blocks-per-Fragment display budgets',
            'Stamp the candidate policy; reject resuming the earlier top-2 profile'],
            controlled='Same repaired graphs, initial recall, navigation previews, prompts, models, explicit-request policy and evidence-window limits. Automatic source lookup remains disabled. Fresh Full only.',
            interpretation='Compare against the immediately preceding top-2 Full (1315/1540). Initial-only is an unchanged historical reference because it never executes this selection branch.')
        write(PLAN, plan)
    if EXECUTION_FIXES:
        plan = read(PLAN)
        plan.update(changes=['Exclude seen endpoints and deduplicate by node before the graph neighbor limit',
            'Refresh candidates and relationships before the final post-expansion answer',
            'Validate contradictory or seedless retrieval decisions and allow one merged correction',
            'Keep two graph calls; normally at most three merged answers, at most four with one correction'],
            controlled='Same repaired graphs, all-reached-Fragment pool, initial recall, window budgets and models as the immediately preceding 1311/1540 Full. No source backlookup or invented seeds.',
            interpretation='Full jointly validates the execution repairs; the two graph and evidence-window budgets are unchanged. Old initial-only is a reference; its budget is zero and it never invokes decision correction.')
        write(PLAN, plan)
    if EVENT_GRAPHS:
        plan = read(PLAN)
        plan.update(changes=['Apply the same current Full QA to two immutable historical event graphs'],
            graph_prefixes=GRAPH_PREFIXES, cache_root=str(CACHE_ROOT), capture_final_context=True,
            controlled='Current Full flags/models/recall/windows/expansion repairs are identical in both arms. Historical EVENT merge-on and merge-off graphs are reused without rebuilding or altering raw sessions.',
            interpretation='The 1238/1540 graph and the 105 updates with 52 WRONG_MERGE labels are the same build. Compare against the same-era merge-off graph under current Full. The newer repaired-graph 1318/1540 is a different build-version reference, not an isolated EVENT merge control.')
        write(PLAN, plan)
    if RECALL_BUDGET:
        plan = read(PLAN)
        plan.update(changes=['Limit initial evidence seeds to 50% of the per-layer budget after the unchanged vector candidate search'],
            initial_limits={'full': [2, 10, 20, 5, 3], 'half_initial': [1, 5, 10, 3, 1]},
            controlled='Same repaired graphs, vector candidate pools, prompts, navigation preview limits, evidence windows, models and expansion/repair budgets. Both arms are fresh independent QA runs.',
            interpretation='This halves formal initial evidence limits, not all initial prompt tokens. Navigation previews may show removed seeds, and per-layer shortages affect actual counts. Record both explicitly.')
        write(PLAN, plan)
    if ABSTRACTION_SOURCES:
        plan = read(PLAN)
        plan.update(changes=['Apply identical current Full QA to historical Fragment-based and event-grounded abstraction graphs'],
            capture_final_context=False,
            controlled='Same-era graph builds and raw-session preprocessing, shared original recall budgets, prompts, navigation limits, models, strict Fragment access, window and expansion/repair policies. Fresh independent answers in both arms; no rebuilding.',
            interpretation='Compare the new matched Fragment and event QA arms. Historical 1245/1231 scores use old QA; the repaired-input 1326 graph is a different construction reference. Independent offline builds also differ through extraction/abstraction randomness; raw Fragment equality is checked explicitly.')
        write(PLAN, plan)
    if MODEL_FULL:
        plan = read(PLAN)
        plan.update(changes=['Switch only the QA model to gpt-5-mini on the matched Event-grounded graph'],
            model_options={'reasoning_effort': 'medium', 'max_completion_tokens': 8192},
            controlled='Same Event-grounded namespaces/cache, original recall budget, current Full prompt/navigation/expansion/window rules and gpt-4o-mini Judge as the 1317/1540 gpt-4.1-mini reference. No build or other QA-policy change.',
            interpretation='Model-only QA comparison. Output tokens include provider-reported reasoning tokens; token totals and prices should be compared with that model difference in mind.')
        write(PLAN, plan)
    if REBUILT_MODELS and not V4_MODELS:
        catalog = read(OUTPUT / 'model_catalog.json')
        probe = read(OUTPUT / 'model_probe.json')
        if ('deepseek-v3.2' not in catalog['v3_2_model_ids'] or
                len(probe['probes']) != 2 or any(p['status'] != 'complete' for p in probe['probes'])):
            raise RuntimeError('The exact DeepSeek model and both modes must pass the live probe')
        modes = {p['thinking']: p for p in probe['probes']}
        if not modes['enabled']['has_reasoning_content']:
            raise RuntimeError('Live response did not confirm thinking mode')
        plan = read(PLAN)
        plan.update(qa_models_by_arm=QA_MODELS_BY_ARM, model_options_by_arm=MODEL_OPTIONS_BY_ARM,
            models={'qa_by_arm': QA_MODELS_BY_ARM, 'judge': 'gpt-4o-mini'},
            api_env_path='/data/users/zzy/RUC/.env', cache_root=str(CACHE_ROOT),
            api_timeout_seconds=600,
            graph_prefix='locomo_adapt_fixed_20261107', source_nodes=4383,
            model_probe_sha256=sha(OUTPUT / 'model_probe.json'),
            unavailable_modes={'deepseek_non_thinking': {
                'reason': 'All tested disable switches and the unsuffixed dated model still returned reasoning_content and positive reasoning_tokens. No falsely labeled non-thinking benchmark is run.',
                'probe_files': ['model_probe_official_toggle.json', 'model_probe.json',
                    'model_probe_versioned.json', 'model_probe_toggle_matrix.json']}},
            changes=['Use repaired chronological/name-correct rebuilt graphs for every QA model',
                'Run confirmed DeepSeek-V3.2 thinking mode with max_tokens=8192',
                'Run GPT-5-mini with its existing medium/8192 adapter on the same repaired graphs'],
            controlled='Same 10 repaired rebuilt graphs, current Full QA prompt/recall/navigation/window/expansion/repair rules, original initial budget, and GPT-4o-mini Judge. QA model and declared model-specific inference options vary. No new build or old-answer import.',
            interpretation='Compare against the repaired-graph GPT-4.1-mini 1326/1540 reference. The historical Event-grounded graph scores 1317/1301 use different graphs and stay separate. DeepSeek prices are unknown until independently configured; report actual tokens and calls.')
        write(PLAN, plan)
    if V4_MODELS:
        catalog = read(OUTPUT / 'model_catalog.json'); probe = read(OUTPUT / 'model_probe.json')
        smoke = read(OUTPUT / 'smoke_summary.json')
        if (smoke['status'] != 'complete' or not smoke.get('source_unchanged') or
                {p['arm'] for p in smoke['probes'] if p['status'] == 'complete'} != set(ARMS)):
            raise RuntimeError('Both real V4 QA/Judge smoke tests must pass')
        verified = {p['requested_model']: p for p in probe['probes']}
        for arm, model in QA_MODELS_BY_ARM.items():
            p = verified.get(model, {})
            if (model not in catalog['matching_model_ids'] or p.get('status') != 'complete'
                    or p.get('response_model') != model or not p.get('has_reasoning_content')
                    or p.get('max_tokens') != MODEL_OPTIONS_BY_ARM[arm]['max_tokens']
                    or p.get('reasoning_effort') != MODEL_OPTIONS_BY_ARM[arm]['reasoning_effort']
                    or p.get('finish_reason') != 'stop'):
                raise RuntimeError(f'Exact V4 model/thinking probe failed: {model}')
        plan = read(PLAN)
        plan.update(qa_models_by_arm=QA_MODELS_BY_ARM, model_options_by_arm=MODEL_OPTIONS_BY_ARM,
            models={'qa_by_arm': QA_MODELS_BY_ARM, 'judge': 'gpt-4o-mini'},
            api_env_path='/data/users/zzy/RUC/.env', cache_root=str(CACHE_ROOT), api_timeout_seconds=600,
            graph_prefix='locomo_adapt_fixed_20261107', source_nodes=4383,
            model_probe_sha256=sha(OUTPUT / 'model_probe.json'),
            smoke_summary_sha256=sha(OUTPUT / 'smoke_summary.json'),
            auxiliary_code_sha256={'core/infrastructure/usage_ledger.py': sha(PROJECT / 'core/infrastructure/usage_ledger.py')},
            qa_parallel_scope='per_model_arm', max_total_question_workers=100,
            changes=['One fresh Full QA run for DeepSeek-V4-Flash and DeepSeek-V4-Pro',
                'Both use explicit thinking enabled, high effort, max_tokens=32768 and 600-second timeout',
                'Run both independent model arms concurrently at 50 question threads each'],
            controlled='Same repaired rebuilt graphs, Full prompts, original seed budgets, evidence windows, explicit expansion/repair policy, and GPT-4o-mini Judge. Only QA model identity changes between these two arms. No building, category routing, gold input or imported answers.',
            interpretation='Use raw per-category counts and identical-answer Judge normalization. Provider tokens include reasoning; unconfigured prices remain unknown. Per-model timings share relay resources. Live probes and single-question smoke tests are outside the fresh 1540-question main arms.')
        write(PLAN, plan)
    if GRAPH_DEPTH:
        probe = read(OUTPUT / 'graph_probe.json')
        if probe['status'] != 'complete' or not probe['all_queries_match_offline_bfs']:
            raise RuntimeError('Live graph radius queries have not passed the BFS comparison')
        plan = read(PLAN)
        plan.update(graph_depth_by_arm={arm: int(arm[-1]) for arm in ARMS},
            graph_probe_sha256=sha(OUTPUT / 'graph_probe.json'), graph_prefix='locomo_adapt_fixed_20261107',
            api_env_path='/data/users/zzy/RUC/.env', api_timeout_seconds=600,
            cache_root=str(CACHE_ROOT), source_nodes=4383, pythonhashseed='0',
            scheduling='Sequential arms, one shared 50-worker question pool per arm',
            changes=['Change only the inclusive radius of each explicitly requested Neo4j query: 1, 2 or 3 hops',
                'Retain at most two expansions, 50 new neighboring endpoints per query, unchanged seed hydration',
                'Add per-question thread-isolated provider usage, queue/Judge timings and raw graph-distance traces'],
            controlled='Same repaired graphs, QA/Judge models, initial recall, prompts, semantic/navigation previews, source-access policy and evidence-window budgets. Fresh 2-hop control, then 1-hop and 3-hop. No category/gold routing.',
            interpretation='Radius k returns distances 1 through k, sorted by distance then ID, capped at 50 new endpoints. Hydrated seeds have distance zero and are recorded separately. Historical 1326 is only a reference. Timing differences are observational single-run measurements; sequential arms avoid our own concurrent benchmark contention.',
            metrics=['Question/category accuracy and paired answer/grade flips', 'QA, Judge, queue, graph query and total latency distributions',
                'Per-question QA/Judge/embedding API calls and input/output tokens, including returned retries',
                'Actual returned hop/layer counts, cap saturation, seed admission, expansion rounds and stop reasons',
                'Evidence-window budgets/utilization, initial prompt/recall equality, worker CPU/RSS and batch throughput'])
        write(PLAN, plan)
        if GRAPH_DEPTH_FOUR:
            plan.update(scheduling='One fresh 4-hop arm with 50 question workers; reuse immutable completed 2/3-hop references',
                changes=['Change only the inclusive graph-query radius to four hops',
                    'Preserve the existing two-query, 50-new-neighbor, seed hydration and evidence-window policies',
                    'Retain all per-question usage/timing/graph traces and perform paired analysis against prior 2/3-hop outputs'],
                controlled='Same repaired graphs, GPT-4.1-mini QA, GPT-4o-mini Judge, prompts, initial recall, first-round Fragment mask and window limits as the completed 1/2/3-hop experiment. Only the new 4-hop arm is generated.',
                interpretation='The 2/3-hop references are completed earlier runs, not freshly rerun controls. Preserve their raw scores and code fingerprints; independent generation, ranking and API-load variation limit causal interpretation.',
                reference_artifacts_sha256={str(p): sha(p) for p in (
                    ROOT / 'locomo_expansion_depth_20261108/plan.json',
                    ROOT / 'locomo_expansion_depth_20261108/final_validation.json',
                    ROOT / 'locomo_expansion_depth_outcome_20261108.json')})
            write(PLAN, plan)

        if GRAPH_NEIGHBOR_WINDOWS:
            node_probe = read(OUTPUT / 'node_window_probe.json')
            if node_probe['status'] != 'complete' or len(node_probe['checks']) != 10:
                raise RuntimeError('Node window has not passed all ten source-namespace formatting checks')
            plan.update(scheduling='Fresh 3-hop and 4-hop window arms sequentially; 50 question workers each',
                node_window_probe_sha256=sha(OUTPUT / 'node_window_probe.json'),
                changes=['Remove the 50-new-endpoint cutoff; namespace node count is a complete result bound',
                    'Keep every reached Fragment in the existing 8000-token raw block selector',
                    'Select complete additional non-Fragment nodes with the same local question-ranking function under 8000 tokens',
                    'Retain every initial evidence node; accumulate the full retrieved pool while restricting answer evidence and citations to selected nodes'],
                controlled='Same immutable repaired graphs, models, initial recall, merged decision/answer prompts, two graph rounds, Fragment path masks, raw evidence window and retries. No extra LLM calls or global source lookups. New neighbor-pool and structured-evidence policies apply only after graph expansion.',
                interpretation='8000 tokens apply to the accumulated additional structured evidence per answer, separately from unchanged initial evidence and the raw Fragment budget. Whole-node selection preserves IDs, layers, dates and participants. Existing fixed relationship/navigation display rules remain. Compare each arm to its own capped-radius reference; independent generation/load differences remain.',
                reference_artifacts_sha256={str(p): sha(p) for p in (
                    ROOT / 'locomo_expansion_depth_20261108/plan.json',
                    ROOT / 'locomo_expansion_depth_20261108/final_validation.json',
                    ROOT / 'locomo_expansion_depth_outcome_20261108.json',
                    ROOT / 'locomo_expansion_depth4_20261108/plan.json',
                    ROOT / 'locomo_expansion_depth4_20261108/final_validation.json',
                    ROOT / 'locomo_expansion_depth4_outcome_20261108.json')})
            write(PLAN, plan)

    if FRAGMENT_DIVERSITY_SUBSET:
        plan=read(PLAN);selection=read(OUTPUT / 'selection.json')
        plan.update(expected_per_arm=selection['total'],
            subset_artifacts_sha256={name:sha(OUTPUT/name) for name in ('subset.json','selection.json','offline_cap_replay.json')},
            source_indices_by_conversation=selection['source_indices_by_conversation'],subset_categories=selection['categories'],
            scheduling='Four fresh 76-question subset arms sequentially, 50 question workers each',
            changes=['On a fixed union of previously graph-expanded questions, compare max_fragments=12 with zero/unlimited',
                'Run fresh same-radius 12-source controls; preserve all other 3/4-hop full-candidate/window settings'],
            controlled='Immutable rebuilt graphs; same fixed question positions in all four arms; same models, 8000 raw tokens,64 blocks,8 blocks/source,8000 additional structured tokens and max2 graph queries. Only the distinct Fragment-source cap differs within each same-radius pair.',
            interpretation='This is a preselected 76-question expansion-enriched diagnostic, not an overall 1540-question score. Fresh initial decisions may differ; report actual expansion and paired subgroups. Selection uses prior expansion calls only, never correctness or question type.',
            reference_artifacts_sha256={**plan['reference_artifacts_sha256'],**selection['source_result_sha256']})
        write(PLAN,plan)

    if FRAGMENT_BM25:
        probe = read(OUTPUT / 'bm25_probe.json')
        if probe['status'] != 'complete' or not probe['default_views_reproduced'] or not probe['only_retrieved_sources']:
            raise RuntimeError('BM25 preflight did not reproduce the existing source windows')
        plan = read(PLAN)
        plan.update(scheduling='One fresh 1540-question BM25 arm, 50 question workers',
            changes=['Replace only Fragment block scores with Okapi BM25, k1=1.2 and b=0.75',
                'Use positive Robertson IDF and word-term document length; no name, number or role bonuses',
                'Preserve block boundaries, preprocessing, source access, budgets and chronological display'],
            controlled='Default Full on the same repaired 4383-node graphs. GPT-4.1-mini QA/GPT-4o-mini Judge, 2-hop radius, max2 graph calls, 50 new endpoints, initial recall and prompts unchanged. Raw windows retain max12 sources/64 blocks/8 blocks per source/8000 tokens. No structured-node ranking change, building or gold/category routing.',
            interpretation='One new full run; compare to the immutable completed same-graph 2-hop 1327/1540 reference. Independent generation and API-load differences remain; preserve raw scores and add exact-answer shared-Judge paired views and actual-expansion subgroups.',
            bm25_probe_sha256=sha(OUTPUT / 'bm25_probe.json'),
            bm25={'k1':1.2,'b':0.75,'idf':'log(1+(N-df+0.5)/(df+0.5))',
                'corpus':'all blocks in currently retrieved Fragment pool','length':'preprocessed word terms',
                'tokenization':'same existing word preprocessing and speaker text as the Full selector',
                'distinct_query_terms':True,'extra_bonuses':False,
                'parameter_source':'https://lucene.apache.org/core/10_3_2/core/org/apache/lucene/search/similarities/BM25Similarity.html'},
            reference_artifacts_sha256={str(p):sha(p) for p in (
                BEFORE['bm25_2'],ROOT/'locomo_expansion_depth_outcome_20261108.json',
                ROOT/'locomo_expansion_depth_20261108/final_validation.json')})
        write(PLAN,plan)

    if LAYER_CEILING:
        probe=read(OUTPUT/'layer_ceiling_probe.json')
        if probe['status']!='complete' or not probe['all_masks_verified'] or not probe['all_queries_match_masked_bfs']:
            raise RuntimeError('Layer mask preflight did not pass')
        plan=read(PLAN)
        plan.update(scheduling='One fresh 1540-question Layer<=3 arm, 50 question workers',
            changes=['Mask Layer4+ nodes and every incident edge only in the QA view',
                'Apply the layer ceiling to memory, vector candidates, navigation, Neo4j paths and seed hydration'],
            controlled='Current default Full: repaired 4383-node source, weighted_terms Fragment windows, GPT-4.1-mini QA/GPT-4o-mini Judge, 2-hop radius, max2 graph queries,50 new endpoints. All initial recall and window budgets unchanged. Source graph/cache/build preserved.',
            interpretation='Compare to immutable completed same-graph 2-hop Full1327/1540. Only five Layer4 nodes exist in five conversations; report source-with-L4 and source-without-L4 separately, never attribute score fluctuations in unmodified graphs to Layer4.',
            layer_ceiling_probe_sha256=sha(OUTPUT/'layer_ceiling_probe.json'),
            reference_artifacts_sha256={str(p):sha(p) for p in (BEFORE['layer3_only_2'],ROOT/'locomo_expansion_depth_outcome_20261108.json')})
        write(PLAN,plan)

    if RECURSIVE_LAYER_QA:
        probe=read(OUTPUT/'recursive_mask_probe.json')
        if not probe['all_masks_verified'] or not probe['all_live_queries_match_bfs']:raise RuntimeError('Recursive graph mask preflight failed')
        plan=read(PLAN);plan.update(graph_prefix='locomo_recursive_patterns_t30_20261109',source_nodes=5760,
            recursive_mask_probe_sha256=sha(OUTPUT/'recursive_mask_probe.json'),
            scheduling='Three fresh1540-question arms sequentially;50 workers each, same QA/Judge',
            changes=['Compare Full with QA-visible Layer<=3 and Layer<=2 on the same completed recursive-pattern graphs',
                     'Mask nodes and every incident edge in memory/vector/navigation/Neo4j queries; keep source files/graphs intact'],
            controlled='GPT-4.1-mini QA/GPT-4o-mini Judge; same prompts,2-hop radius,max2 queries,50 new neighbors,weighted_terms Fragment windows,12 sources/64 blocks/8000 tokens. Automatic source lookup remains disabled.',
            interpretation='QA-visible layer ablations only, not removal during offline construction. Contemporary new Full is the primary reference; old1327 Full uses a different source graph and is historical context only.')
        write(PLAN,plan)


def qa(arm):
    plan = frozen()
    if valid(arm):
        return
    from experiment.run_locomo_ablation import VARIANTS, qa as existing_qa
    from experiment.run_longmemeval import QA_OPTION_DEFAULTS
    for key in list(QA_OPTION_DEFAULTS) + ['QA_REPLAY_INITIAL_FILE', 'QA_CAPTURE_INITIAL',
                                         'QA_CAPTURE_CONTEXT', 'LOCOMO_QA_CATEGORIES']:
        os.environ.pop(key, None)
    if REBUILT_MODELS:
        for key in ('DEEPSEEK_QA_MODEL', 'DEEPSEEK_THINKING_MODE', 'DEEPSEEK_MAX_OUTPUT_TOKENS',
                    'DEEPSEEK_THINKING_PARAMETER', 'DEEPSEEK_REASONING_EFFORT'):
            os.environ.pop(key, None)
        options = MODEL_OPTIONS_BY_ARM[arm]
        if 'enable_thinking' in options:
            os.environ.update(DEEPSEEK_QA_MODEL=qa_model_for(arm),
                DEEPSEEK_THINKING_MODE='enabled' if options['enable_thinking'] else 'disabled',
                DEEPSEEK_THINKING_PARAMETER='enable_thinking',
                DEEPSEEK_MAX_OUTPUT_TOKENS=str(options['max_tokens']))
        elif 'thinking' in options:
            os.environ.update(DEEPSEEK_QA_MODEL=qa_model_for(arm),
                DEEPSEEK_THINKING_MODE=options['thinking']['type'], DEEPSEEK_THINKING_PARAMETER='thinking',
                DEEPSEEK_MAX_OUTPUT_TOKENS=str(options['max_tokens']),
                DEEPSEEK_REASONING_EFFORT=options['reasoning_effort'])
    runtime_options = {**flags(arm), **({'QA_CAPTURE_CONTEXT': 'true'} if EVENT_GRAPHS and not ABSTRACTION_SOURCES else {})}
    VARIANTS[arm] = {'prefix': GRAPH_PREFIXES[arm] if EVENT_GRAPHS or RECURSIVE_LAYER_QA else 'locomo_adapt_fixed_20261107',
                     'qa': runtime_options}
    if qa_path(arm).exists():
        path = qa_path(arm)
        shutil.copy2(path, path.with_name(f'results.before_resume_{int(datetime.now().timestamp())}.json'))
    import resource
    started = time.perf_counter(); resources_before = resource.getrusage(resource.RUSAGE_SELF)
    existing_qa(argparse.Namespace(variant=arm, output_root=OUTPUT, qa_model=qa_model_for(arm),
        qa_parallel=50, fresh=False, dataset=OUTPUT/'subset.json' if FRAGMENT_DIVERSITY_SUBSET else None, replay_initial=None))
    duration = time.perf_counter() - started; resources_after = resource.getrusage(resource.RUSAGE_SELF)
    data = read(qa_path(arm)); data.update(fragment_access_profile=PROFILE, arm=arm,
        code_sha256=plan['code_sha256'], reused_previous_experiment_answers=False)
    if FRAGMENT_DIVERSITY_SUBSET:
        data.update(source_indices_by_conversation=plan['source_indices_by_conversation'],
            subset_scope='Fixed prior-expanded union, not the full benchmark',original_dataset=str(PROJECT/'locomo/data/locomo10.json'))
    if REBUILT_MODELS:
        data.update(qa_model_options=MODEL_OPTIONS_BY_ARM[arm],
            api_env_path=plan['api_env_path'], graph_prefix=plan['graph_prefix'])
    if GRAPH_DEPTH:
        measurements_path = qa_path(arm).parent / 'batch_measurements.json'
        measurements = read(measurements_path) if measurements_path.exists() else {'attempts': []}
        measurements['attempts'].append({'seconds': duration,
            'cpu_user_seconds': resources_after.ru_utime - resources_before.ru_utime,
            'cpu_system_seconds': resources_after.ru_stime - resources_before.ru_stime,
            'peak_rss_kib': resources_after.ru_maxrss,
            'completed_at': datetime.now().isoformat()})
        write(measurements_path, measurements)
        data.update(graph_depth_profile={'depth': int(arm[-1]), 'max_expansions': 2,
            'neighbor_cap': 0 if GRAPH_NEIGHBOR_WINDOWS else 50,
            'candidate_policy': 'all_namespace' if GRAPH_NEIGHBOR_WINDOWS else 'capped',
            'additional_structured_token_budget': 8000 if GRAPH_NEIGHBOR_WINDOWS else 0,
            'pythonhashseed': os.getenv('PYTHONHASHSEED')}, batch_measurements=measurements)
    write(qa_path(arm), data)
    if not valid(arm):
        raise RuntimeError(f'Fragment access/call/layer audit failed: {arm}')
    frozen()


def report():
    if RECURSIVE_LAYER_QA:return report_recursive_layers()
    frozen()
    if not all(valid(arm) for arm in ARMS):
        raise RuntimeError('The new Full and ablations are incomplete')
    from experiment.analyze_locomo_ablation import summarize_qa, compare_with_shared_judge
    from functools import partial
    compare_with_shared_judge=partial(compare_with_shared_judge,expected_count=expected_questions())
    from experiment.run_strategy_sweep import refresh_markdown_reports
    before = {arm: {'qa': summarize_qa(path)} for arm, path in BEFORE.items()}
    for value in before.values():
        value['tokens'] = token_summary(value['qa'])
    results = {}
    for arm in ARMS:
        if list(qa_path(arm).parent.glob('results.before_resume_*.json')):
            restored = (REBUILT_MODELS or GRAPH_DEPTH) and all(c['result'].get('usage_complete', False)
                for c in read(qa_path(arm))['conversation_results'])
            write(qa_path(arm).parent / 'usage_scope.json', {'complete': bool(restored),
                'reason': 'Prior complete conversation ledgers were restored and successful API replies from retries are included.' if restored else
                    'Final ledger excludes previous attempt snapshots; do not claim full-run token totals'})
        summary = summarize_qa(qa_path(arm))
        results[arm] = {'qa': summary, 'tokens': token_summary(summary, qa_model_for(arm)),
            'audit': audit(read(qa_path(arm)), arm), 'result_sha256': sha(qa_path(arm)),
            'vs_before': compare_with_shared_judge(BEFORE[arm], qa_path(arm)),
            'vs_new_full': compare_with_shared_judge(BEFORE[arm] if REBUILT_MODELS or GRAPH_NEIGHBOR_WINDOWS else depth_control_path() if GRAPH_DEPTH else
                qa_path('depth_2' if GRAPH_DEPTH else 'event_current' if EVENT_GRAPHS else 'full'), qa_path(arm))}
        if GRAPH_DEPTH:
            from experiment.analyze_locomo_ablation import graph_depth_metrics
            results[arm]['metrics'] = graph_depth_metrics(read(qa_path(arm)), qa_model_for(arm))
        if REBUILT_MODELS:
            results[arm]['model_response_metadata'] = {
                str(c['conversation_idx']): c['result']['model_response_metadata']
                for c in read(qa_path(arm))['conversation_results']}
    # Existing w/o Fragment really contains no originals under the historical policy.
    old_fragment = read(BEFORE['without_fragment'])
    rows = [r for c in old_fragment['conversation_results'] for r in c['result']['results']]
    if any(r['stats']['fragment_context_count'] or r['stats']['evidence_nodes_by_layer'].get('0')
           or any(t['selection']['available_fragments'] or t['selection']['selected_tokens']
                  for t in r['stats']['evidence_selection_trace']) for r in rows):
        raise RuntimeError('Historical Fragment ablation contained raw originals')
    outcome = {'status': 'complete', 'profile': PROFILE, 'recorded_at': datetime.now().isoformat(),
        'before': before, 'results': results, 'source_unchanged': True,
        'historical_without_fragment': {'checked': len(rows), 'original_fragments': 0, 'original_tokens': 0,
            'reverse_lookup_bug_affected_this_raw_channel': False,
            'comparison_scope': 'The Fragment mask is valid. Its historical executor policy differs; do not splice it into the new ablation table.'}}
    if GRAPH_DEPTH:
        pairs = {}
        comparisons = ([(BEFORE['layer3_only_2'],'layer3_only_2','full_2')] if LAYER_CEILING else
            [(BEFORE['bm25_2'],'bm25_2','weighted_terms_2')] if FRAGMENT_BM25 else
            [(qa_path(f'limit12_{h}'),f'nolimit_{h}',f'limit12_{h}') for h in (3,4)] +
            [(BEFORE[f'limit12_{h}'],f'limit12_{h}',f'prior_window_{h}') for h in (3,4)] if FRAGMENT_DIVERSITY_SUBSET else
            [(BEFORE[arm], arm, 'capped_depth_' + arm[-1]) for arm in ARMS] if GRAPH_NEIGHBOR_WINDOWS else
            [(depth_control_path(), arm, 'depth_2') for arm in (ARMS if GRAPH_DEPTH_FOUR else ('depth_1', 'depth_3'))])
        if GRAPH_DEPTH_FOUR:
            comparisons.append((BEFORE['depth_3_reference'], 'depth_4', 'depth_3'))
        for reference, arm, reference_name in comparisons:
            pair = compare_with_shared_judge(reference, qa_path(arm), include_rows=True)
            rows = pair.pop('paired_rows')
            pair['initial_equality'] = {name: {'equal': sum(
                getter(r['reference']) == getter(r['candidate']) for r in rows),
                'different_positions': [r['position'] for r in rows if getter(r['reference']) != getter(r['candidate'])]}
                for name, getter in {
                    'candidate_pools': lambda r: r['stats']['initial_recall']['candidate_ids_by_layer'],
                    'retained_evidence': lambda r: r['stats']['initial_recall']['retained_ids_by_layer'],
                    'navigation_previews': lambda r: r['stats']['initial_navigation'],
                    'first_answer_prompt': lambda r: r['stats']['evidence_selection_trace'][0]['prompt_sha256']}.items()}
            pairs[arm + '_vs_' + reference_name] = pair
        outcome.update(pairs=pairs, source_graph_prefix='locomo_adapt_fixed_20261107', source_nodes=4383,
            depth_definition='Inclusive distances 1..k per graph call; two calls at most; 50 new neighboring endpoints plus hydrated seeds',
            historical_reference='1326/1540 is a previous run; use the fresh depth_2 arm for the controlled comparison')
        if GRAPH_DEPTH_FOUR or GRAPH_NEIGHBOR_WINDOWS or FRAGMENT_BM25 or LAYER_CEILING:
            from experiment.analyze_locomo_ablation import export_graph_depth_metrics
            outcome.update(historical_reference='Completed same-graph 2-hop 1327 and 3-hop 1334 references; only the 4-hop arm is new.',
                exports=export_graph_depth_metrics(OUTPUT, results))
        if FRAGMENT_BM25:
            outcome.update(historical_reference='Completed default 2-hop Full: 1327/1540; only Fragment BM25 is newly generated.',
                fragment_ranker=read(PLAN)['bm25'], bm25_preflight=read(OUTPUT/'bm25_probe.json'))
        if LAYER_CEILING:
            outcome.update(historical_reference='Completed default 2-hop Full1327/1540; new Layer<=3 arm only.',
                layer_ceiling_probe=read(OUTPUT/'layer_ceiling_probe.json'))
        if GRAPH_NEIGHBOR_WINDOWS:
            outcome.update(historical_reference='Each window arm uses its completed same-radius capped reference; only the two window arms are newly generated.',
                graph_candidate_policy='all_reachable_within_radius', additional_structured_token_budget=8000,
                window4_vs_window3=compare_with_shared_judge(qa_path('nolimit_3' if FRAGMENT_DIVERSITY_SUBSET else 'window_3'),
                    qa_path('nolimit_4' if FRAGMENT_DIVERSITY_SUBSET else 'window_4')))
        if FRAGMENT_DIVERSITY_SUBSET:
            outcome.update(subset_only=True,expected_per_arm=expected_questions(),
                selection=read(OUTPUT/'selection.json'),historical_reference='Prior full-run outputs projected onto the exact same subset; fresh limit12 arms are the main controls.')
    elif V4_MODELS:
        outcome.update(qa_models_by_arm=QA_MODELS_BY_ARM, model_options_by_arm=MODEL_OPTIONS_BY_ARM,
            source_graph_prefix='locomo_adapt_fixed_20261107', source_nodes=4383,
            pro_vs_flash=compare_with_shared_judge(qa_path('v4_flash'), qa_path('v4_pro')))
    elif REBUILT_MODELS:
        outcome.update(qa_models_by_arm=QA_MODELS_BY_ARM, model_options_by_arm=MODEL_OPTIONS_BY_ARM,
            source_graph_prefix='locomo_adapt_fixed_20261107', source_nodes=4383,
            unavailable_modes=read(PLAN)['unavailable_modes'],
            deepseek_vs_gpt5=compare_with_shared_judge(qa_path('gpt5_mini'), qa_path('deepseek_thinking')))
    elif MODEL_FULL:
        outcome['gpt5_vs_gpt41'] = results['event_current']['vs_before']
    elif ABSTRACTION_SOURCES:
        outcome['fragment_vs_event'] = compare_with_shared_judge(qa_path('event_current'), qa_path('fragment_source'))
        outcome['event_repeat_vs_previous'] = compare_with_shared_judge(BEFORE['event_current_previous_full'], qa_path('event_current'))
    elif EVENT_GRAPHS:
        outcome['merge_vs_control'] = compare_with_shared_judge(qa_path('event_current'), qa_path('event_merge'))
        outcome['vs_repaired_reference'] = compare_with_shared_judge(BEFORE['full'], qa_path('event_merge'))
    elif RECALL_BUDGET:
        pair = compare_with_shared_judge(qa_path('full'), qa_path('half_initial'), include_rows=True)
        paired_rows = pair.pop('paired_rows')
        different = [r['position'] for r in paired_rows
            if r['reference']['stats']['initial_recall']['candidate_ids_by_layer']
            != r['candidate']['stats']['initial_recall']['candidate_ids_by_layer']]
        outcome.update(half_vs_full=pair, initial_pool_comparison={
            'questions': 1540, 'identical_candidate_pools': 1540 - len(different),
            'different_positions': different})
    elif FULL_WINDOW:
        outcome['vs_initial_only'] = compare_with_shared_judge(BEFORE['without_expansion'], qa_path('full'))
    write(OUTCOME, outcome)
    summary = read(ROOT / 'summary.json'); summary[SUMMARY_KEY] = outcome
    write(ROOT / 'summary.json', summary)
    refresh_markdown_reports()
    print(json.dumps({arm: {'correct': value['qa']['correct'], 'tokens': value['tokens']}
                      for arm, value in results.items()}), flush=True)


def report_recursive_layers():
    frozen()
    if not all(valid(arm) for arm in ARMS):raise RuntimeError('Recursive layer QA is incomplete')
    from experiment.analyze_locomo_ablation import summarize_qa,compare_with_shared_judge,graph_depth_metrics,export_graph_depth_metrics
    from experiment.run_strategy_sweep import refresh_markdown_reports
    results={}
    for arm in ARMS:
        data=read(qa_path(arm));q=summarize_qa(qa_path(arm))
        results[arm]={'qa':q,'tokens':token_summary(q),'audit':audit(data,arm),
                     'metrics':graph_depth_metrics(data),'result_sha256':sha(qa_path(arm))}
    pairs={arm+'_vs_full_2':compare_with_shared_judge(qa_path('full_2'),qa_path(arm),include_rows=True)
           for arm in ARMS if arm!='full_2'}
    for name,pair in pairs.items():write(OUTPUT/(name+'_paired_rows.json'),pair.pop('paired_rows'))
    outcome={'status':'complete','profile':PROFILE,'recorded_at':datetime.now().isoformat(),'results':results,'pairs':pairs,
             'source_graph_prefix':'locomo_recursive_patterns_t30_20261109','source_nodes':5760,'source_unchanged':True,
             'mask_probe':read(OUTPUT/'recursive_mask_probe.json'),'historical_full':summarize_qa(BEFORE['full_2']),
             'exports':export_graph_depth_metrics(OUTPUT,results,max_layer=6),
             'scope':'Three fresh1540-question same-graph QA-visible layer arms. No building or source writes; gold/category for scoring/reporting only.'}
    write(OUTCOME,outcome);summary=read(ROOT/'summary.json');summary[SUMMARY_KEY]=outcome;write(ROOT/'summary.json',summary)
    refresh_markdown_reports();print(json.dumps({a:v['qa']['correct'] for a,v in results.items()}),flush=True)


def run():
    if V4_MODELS:
        return run_parallel_models()
    prepare()
    with (OUTPUT / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {'status': 'running', 'pid': os.getpid(), 'started_at': datetime.now().isoformat(), 'completed': []}
        try:
            for arm in ARMS:
                for attempt in range(1, 4):
                    if valid(arm):
                        break
                    status.update(active=arm, attempt=attempt); write(OUTPUT / 'status.json', status)
                    command = [sys.executable, '-u', str(Path(__file__).resolve()), 'qa', '--arm', arm]
                    if GRAPH_DEPTH:
                        command.append('--recursive-layer-qa' if RECURSIVE_LAYER_QA else '--layer-ceiling' if LAYER_CEILING else '--fragment-bm25' if FRAGMENT_BM25 else '--fragment-diversity' if FRAGMENT_DIVERSITY_SUBSET else '--neighbor-windows' if GRAPH_NEIGHBOR_WINDOWS else '--graph-depth-four' if GRAPH_DEPTH_FOUR else '--graph-depth')
                    elif REBUILT_MODELS:
                        command.append('--rebuilt-models')
                    elif MODEL_FULL:
                        command.append('--gpt5-full')
                    elif ABSTRACTION_SOURCES:
                        command.append('--abstraction-sources')
                    elif RECALL_BUDGET:
                        command.append('--recall-budget')
                    elif EVENT_GRAPHS:
                        command.append('--event-graphs')
                    elif EXECUTION_FIXES:
                        command.append('--execution-fixes')
                    elif FULL_WINDOW:
                        command.append('--full-window')
                    with (OUTPUT / (arm + '.log')).open('a', buffering=1) as log:
                        child = subprocess.Popen(command,
                            cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                        status['qa_pid'] = child.pid; write(OUTPUT / 'status.json', status)
                        code = child.wait()
                    if code == 0 and valid(arm):
                        break
                if not valid(arm):
                    raise RuntimeError(f'QA failed after recovery: {arm}')
                status['completed'].append(arm); write(OUTPUT / 'status.json', status)
            report()
            if GRAPH_DEPTH:
                validate_model_results()
            status.update(status='complete', active=None, completed_at=datetime.now().isoformat())
        except BaseException as exc:
            status.update(status='failed', error=str(exc)); raise
        finally:
            write(OUTPUT / 'status.json', status)


def run_parallel_models():
    """Keep the two model arms independent, with retries only for unscored rows."""
    prepare()
    with (OUTPUT / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {'status': 'running', 'pid': os.getpid(), 'started_at': datetime.now().isoformat(),
                  'completed': [], 'arms': {arm: {'attempt': 0} for arm in ARMS}}
        children = {}
        def launch(arm):
            entry = status['arms'][arm]; entry['attempt'] += 1
            log = (OUTPUT / (arm + '.log')).open('a', buffering=1)
            try:
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                    'qa', '--arm', arm, '--v4-models'], cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
            finally:
                log.close()
            children[arm] = child; entry.update(status='running', pid=child.pid)
            write(OUTPUT / 'status.json', status)
        try:
            for arm in ARMS:
                if valid(arm):
                    status['arms'][arm]['status'] = 'complete'; status['completed'].append(arm)
                else:
                    launch(arm)
            while children:
                for arm, child in list(children.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    del children[arm]
                    if valid(arm):
                        status['arms'][arm].update(status='complete', exit_code=code)
                        status['completed'].append(arm)
                    elif status['arms'][arm]['attempt'] < 3:
                        launch(arm)
                    else:
                        raise RuntimeError(f'QA failed after recovery: {arm}')
                    write(OUTPUT / 'status.json', status)
                if children:
                    time.sleep(2)
            report()
            validate_model_results()
            status.update(status='complete', completed_at=datetime.now().isoformat())
        except BaseException as exc:
            status.update(status='failed', error=str(exc)); raise
        finally:
            write(OUTPUT / 'status.json', status)


def validate_model_results():
    """Reuse the normal audits and verify positions, response identities and retained grades."""
    plan = frozen(); outcome = read(OUTCOME); dataset = read(OUTPUT/'subset.json' if FRAGMENT_DIVERSITY_SUBSET else PROJECT / 'locomo/data/locomo10.json')
    original_dataset=read(PROJECT/'locomo/data/locomo10.json') if FRAGMENT_DIVERSITY_SUBSET else None
    checks = {}
    for arm in ARMS:
        if not valid(arm):
            raise RuntimeError(f'Incomplete model arm: {arm}')
        data = read(qa_path(arm)); positions = {}; counts = Counter(); metadata = {}; requests = Counter()
        for conv in data['conversation_results']:
            index = conv['conversation_idx']; result = conv['result']
            questions = [q for q in dataset[index]['qa'] if q['category'] != 5]
            assert len(result['results']) == len(questions)
            for row in result['results']:
                key = (index, row['index']); assert key not in positions
                q = questions[row['index'] - 1]; gold = '' if q.get('answer') is None else str(q['answer'])
                assert row['question'] == q['question'] and row['category'] == q['category'] and row['expected_answer'] == gold
                if FRAGMENT_DIVERSITY_SUBSET:
                    source_index=plan['source_indices_by_conversation'][str(index)][row['index']-1]
                    original=[q for q in original_dataset[index]['qa'] if q['category']!=5][source_index-1]
                    original_gold='' if original.get('answer') is None else str(original['answer'])
                    assert original['question']==row['question'] and original_gold==row['expected_answer']
                assert not row.get('error') and row['evaluation']['score'] == int(row['evaluation']['label'] == 'CORRECT')
                positions[key] = row; counts[str(row['category'])] += 1
            for kind, values in result['request_stats'].items():
                requests.update({kind + '_' + key: value for key, value in values.items()})
            for model, m in result['model_response_metadata'].items():
                assert m['calls'] == result['usage_stats']['by_model'][model]['calls']
                target = metadata.setdefault(model, {'calls': 0, 'with_reasoning_content': 0,
                    'reasoning_tokens': 0, 'reasoning_tokens_reported_calls': 0,
                    'empty_content_responses': 0, 'length_finish_responses': 0,
                    'response_models': Counter(), 'requested_thinking_modes': Counter(), 'finish_reasons': Counter()})
                for key in ('calls', 'with_reasoning_content', 'reasoning_tokens', 'reasoning_tokens_reported_calls',
                            'empty_content_responses', 'length_finish_responses'):
                    target[key] += m.get(key, 0)
                for key in ('response_models', 'requested_thinking_modes', 'finish_reasons'):
                    target[key].update(m.get(key, {}))
        expected_counts=Counter(plan['subset_categories']) if FRAGMENT_DIVERSITY_SUBSET else Counter({'1':282,'2':321,'3':96,'4':841})
        assert counts == expected_counts and len(positions) == expected_questions()
        qa_meta = metadata[qa_model_for(arm)]; tokens = outcome['results'][arm]['tokens']
        assert tokens['ledger_complete'] and qa_meta['calls'] == tokens['calls']
        assert metadata['gpt-4o-mini']['calls'] >= expected_questions()
        assert metadata['gpt-4o-mini']['requested_thinking_modes'] == {'unspecified': metadata['gpt-4o-mini']['calls']}
        if GRAPH_DEPTH:
            assert qa_meta['requested_thinking_modes'] == {'unspecified': qa_meta['calls']}
            assert all(name.startswith('gpt-4.1-mini') for name in qa_meta['response_models'])
            assert outcome['results'][arm]['metrics']['per_question_usage_reconciles']
        else:
            assert qa_meta['requested_thinking_modes'] == {'enabled': qa_meta['calls']}
            assert set(qa_meta['response_models']) == {qa_model_for(arm)}
        assert qa_meta['reasoning_tokens'] <= tokens['output_tokens']
        history = []
        for backup in sorted(qa_path(arm).parent.glob('results.before_resume_*.json')):
            preserved = 0; errors = []
            for conv in read(backup)['conversation_results']:
                for row in conv['result']['results']:
                    key = (conv['conversation_idx'], row['index'])
                    if list(key) in plan.get('invalid_budget_positions', []):
                        s = row.get('stats', {})
                        assert s.get('fused_llm_calls', 0) > 3 + s.get('retrieval_plan_repair_calls', 0)
                        errors.append({'position': list(key), 'error': 'Excluded duplicate final call exceeded the frozen budget',
                            'original_score': row.get('evaluation', {}).get('score')})
                        continue
                    if row.get('evaluation'):
                        assert row == positions[key]; preserved += 1
                    elif row.get('error'):
                        errors.append({'position': list(key), 'error': row['error']})
            history.append({'path': str(backup), 'sha256': sha(backup),
                            'scored_rows_preserved_unchanged': preserved, 'error_rows_rerun': errors})
        assert outcome['results'][arm]['result_sha256'] == sha(qa_path(arm))
        checks[arm] = {'questions': expected_questions(), 'categories': dict(counts), 'errors': 0,
            'qa_model': qa_model_for(arm), 'qa_tokens': tokens, 'request_stats': dict(requests),
            'model_response_metadata': metadata, 'audit': outcome['results'][arm]['audit'], 'recovery_history': history}
    frozen()
    write(OUTPUT / 'final_validation.json', {'status': 'complete', 'checked_at': datetime.now().isoformat(),
        'profile': PROFILE, 'checks': checks, 'source_unchanged': True, 'code_unchanged': True,
        'original_wrong_results_preserved': not bool(plan.get('invalid_budget_positions')),
        'all_valid_graded_results_preserved': True, 'excluded_invalid_budget_positions': plan.get('invalid_budget_positions', []),
        'dataset_positions_and_categories_verified': True,
        'plan_sha256': sha(PLAN), 'outcome_sha256': sha(OUTCOME), 'tests': plan['tests']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'qa', 'report', 'run'])
    parser.add_argument('--arm')
    parser.add_argument('--full-window', action='store_true', help='Fresh Full with all reached Fragments eligible for block selection')
    parser.add_argument('--execution-fixes', action='store_true', help='Fresh Full with expansion quota, relation refresh and decision repairs')
    parser.add_argument('--event-graphs', action='store_true', help='Current Full on the historical EVENT merge and matched merge-off graphs')
    parser.add_argument('--recall-budget', action='store_true', help='Fresh current Full with original and half initial evidence seed budgets')
    parser.add_argument('--abstraction-sources', action='store_true', help='Current Full on matched Fragment-based and event-grounded historical graphs')
    parser.add_argument('--gpt5-full', action='store_true', help='GPT-5-mini QA only on the current matched Event-grounded Full graph')
    parser.add_argument('--rebuilt-models', action='store_true', help='Confirmed DeepSeek thinking mode and GPT-5-mini on repaired rebuilt graphs')
    parser.add_argument('--v4-models', action='store_true', help='DeepSeek-V4-Flash and V4-Pro Full on repaired rebuilt graphs')
    parser.add_argument('--graph-depth', action='store_true', help='Fresh current Full with inclusive 1/2/3-hop graph radius and timing/usage traces')
    parser.add_argument('--graph-depth-four', action='store_true', help='One fresh 4-hop Full arm against the immutable completed 2/3-hop references')
    parser.add_argument('--neighbor-windows', action='store_true', help='All graph-reached neighbors with additional structured-evidence token windows, at radius 3 and 4')
    parser.add_argument('--fragment-diversity', action='store_true', help='Fixed previously-expanded subset: 12-source vs unlimited Fragment-source windows at radius3/4')
    parser.add_argument('--fragment-bm25', action='store_true', help='One full default 2-hop run with ordinary BM25 Fragment-block ranking')
    parser.add_argument('--layer-ceiling', action='store_true', help='One current default Full QA run keeping Layer0..3 only')
    parser.add_argument('--recursive-layer-qa',action='store_true',help='Full/Layer<=3/Layer<=2 on the new recursive-pattern source graphs')
    args = parser.parse_args()
    if args.recursive_layer_qa or args.layer_ceiling or args.fragment_bm25 or args.fragment_diversity or args.neighbor_windows or args.graph_depth_four or args.graph_depth or args.v4_models or args.rebuilt_models:
        from dotenv import dotenv_values
        os.environ.update({k: v for k, v in dotenv_values('/data/users/zzy/RUC/.env').items() if v is not None})
        configure_recursive_layer_qa() if args.recursive_layer_qa else configure_layer_ceiling() if args.layer_ceiling else configure_fragment_bm25() if args.fragment_bm25 else configure_fragment_diversity() if args.fragment_diversity else configure_neighbor_windows() if args.neighbor_windows else configure_graph_depth_four() if args.graph_depth_four else configure_graph_depth() if args.graph_depth else configure_v4_models() if args.v4_models else configure_rebuilt_models()
    elif args.gpt5_full:
        configure_gpt5_full()
    elif args.abstraction_sources:
        configure_abstraction_sources()
    elif args.recall_budget:
        configure_recall_budget()
    elif args.event_graphs:
        configure_event_graphs()
    elif args.execution_fixes:
        configure_execution_fixes()
    elif args.full_window:
        configure_full_window()
    if args.arm is not None and args.arm not in ARMS:
        parser.error('--arm must belong to the selected experiment profile: ' + ', '.join(ARMS))
    if args.mode == 'qa' and not args.arm:
        parser.error('--arm required')
    os.environ.update(CACHE_DIR=str(CACHE_ROOT), NEO4J_URI='neo4j://localhost:7687',
        MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000')
    if MODEL_FULL or REBUILT_MODELS:
        os.environ.update(REASONING_EFFORT='medium', REASONING_MAX_TOKENS='8192')
    if REBUILT_MODELS or GRAPH_DEPTH:
        os.environ['API_TIMEOUT'] = '600'
    if GRAPH_DEPTH:
        os.environ['PYTHONHASHSEED'] = '0'
    qa(args.arm) if args.mode == 'qa' else {'prepare': prepare, 'report': report, 'run': run}[args.mode]()
