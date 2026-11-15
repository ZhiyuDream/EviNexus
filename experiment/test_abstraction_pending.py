"""Offline regression checks for retained, checkpointed abstraction pools."""

import contextlib
import copy
import io
import json
import hashlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from core.layer3.pending import PendingAbstractionPool
from core.layer3.processor import Layer3Processor
from core.layer3.recursive_processor import HigherLayerProcessor
from core.layer3.fragment_processor import FragmentAbstractionProcessor
from core.layer3.extractor import Layer3Extractor
from core.layer3.clustering import EventClusterer
from core.layer3.higher_extractor import HigherLayerExtractor
from core.layer3.prompt import build_abstraction_prompt, build_pattern_analysis_prompt


def node(name, layer=3, kind=None):
    return {'id': name, 'layer': layer, 'type': kind or ('event' if layer == 2 else 'pattern'),
            'content': 'Evidence for ' + name, 'embedding_idx': 0}


class Cache:
    def __init__(self, nodes=()):
        self.cache = {'metadata': {}, 'nodes': {n['id']: dict(n) for n in nodes}, 'edges': {}}

    def batch_add_nodes(self, nodes):
        self.cache['nodes'].update({n['id']: {**n, 'embedding_idx': 0} for n in nodes})

    def batch_add_edges(self, edges):
        self.cache['edges'].update({e['id']: dict(e) for e in edges})


def higher(cache, threshold=4, grouping=None):
    p = HigherLayerProcessor(None, cache, abstraction_threshold=threshold, min_cluster_size=2)
    p.clusterer = SimpleNamespace(similarity_threshold=.7, min_cluster_size=2,
        cluster_layer2_nodes=Mock(side_effect=grouping or (lambda ns: [ns])))
    p.extractor = SimpleNamespace(abstract_cluster=Mock(return_value={'event_cluster': {'description': 'A higher summary'}}))
    return p


def lower(cache, threshold=4):
    p = Layer3Processor(None, cache, layer2_threshold=threshold, min_cluster_size=2)
    p.clusterer = SimpleNamespace(similarity_threshold=.6, min_cluster_size=2,
        cluster_layer2_nodes=Mock(side_effect=lambda ns: [ns]))
    p.extractor = SimpleNamespace(extract_patterns_from_cluster=Mock(return_value={
        'event_cluster': {'description': 'A grounded summary'}}))
    return p


class PendingTests(unittest.TestCase):
    def setUp(self):
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def test_unclustered_old_nodes_join_less_than_threshold_new_arrivals(self):
        cache = Cache([node(x) for x in 'abcd'])
        p = higher(cache)
        p.clusterer.cluster_layer2_nodes.side_effect = lambda ns: [ns[:2]]
        p.process('test')
        self.assertEqual([n['id'] for n in PendingAbstractionPool(cache, 'recursive_layer3', {}).pending(
            p._nodes_at_layer(3))], ['c', 'd'])
        cache.batch_add_nodes([node('e'), node('f')])
        p.clusterer.cluster_layer2_nodes.side_effect = lambda ns: [ns]
        p.process('test')
        seen = p.extractor.abstract_cluster.call_args.args[0]
        self.assertEqual([n['id'] for n in seen], ['c', 'd', 'e', 'f'])

    def test_no_cluster_signature_skips_unchanged_pool_but_new_node_retries(self):
        cache = Cache([node(x) for x in 'abcd'])
        p = higher(cache, grouping=lambda ns: [])
        p.process('test'); p.process('test')
        self.assertEqual(p.clusterer.cluster_layer2_nodes.call_count, 1)
        cache.batch_add_nodes([node('e')])
        p.process('test')
        self.assertEqual(p.clusterer.cluster_layer2_nodes.call_count, 2)
        self.assertEqual(len(p._nodes_at_layer(4)), 0)

    def test_failed_or_empty_summary_stays_pending_and_can_retry(self):
        for failed in ({'event_cluster': None}, {'error': 'provider failure'},
                       {'event_cluster': {'description': ''}}, {'event_cluster': {'description': 1}}):
            with self.subTest(failed=failed):
                cache = Cache([node(x) for x in 'abcd'])
                p = higher(cache)
                p.extractor.abstract_cluster.return_value = failed
                self.assertEqual(p.process('test')['created_nodes'], [])
                p.extractor.abstract_cluster.return_value = {'event_cluster': {'description': 'Successful retry'}}
                self.assertEqual(len(p.process('test')['created_nodes']), 1)
                self.assertEqual(p.extractor.abstract_cluster.call_count, 2)

    def test_partial_success_only_consumes_successful_group(self):
        cache = Cache([node(x) for x in 'abcd'])
        p = higher(cache, grouping=lambda ns: [ns[:2], ns[2:]])
        p.extractor.abstract_cluster.side_effect = [{'event_cluster': {'description': 'First'}}, {'event_cluster': None}]
        p.process('test')
        pending = PendingAbstractionPool(cache, 'recursive_layer3', {}).pending(p._nodes_at_layer(3))
        self.assertEqual([n['id'] for n in pending], ['c', 'd'])

    def test_failed_cache_write_rolls_back_outputs_without_consuming_sources(self):
        cache = Cache([node(x) for x in 'abcd'])
        p = higher(cache)
        original = cache.batch_add_nodes
        def fail(nodes):
            original(nodes)
            raise RuntimeError('simulated cache write failure')
        cache.batch_add_nodes = fail
        with self.assertRaisesRegex(RuntimeError, 'cache write'):
            p.process('test')
        self.assertFalse(p._nodes_at_layer(4))
        cache.batch_add_nodes = original
        self.assertEqual(len(p.process('test')['created_nodes']), 1)

    def test_resume_preserves_consumed_sources_and_next_output_id(self):
        cache = Cache([node(x) for x in 'abcd'])
        higher(cache).process('test')
        restored = Cache(); restored.cache = json.loads(json.dumps(cache.cache))
        p = higher(restored)
        self.assertFalse(p.process('test')['created_nodes'])
        self.assertEqual(p.extractor.abstract_cluster.call_count, 0)
        restored.batch_add_nodes([node(x) for x in 'efgh'])
        self.assertEqual(p.process('test')['created_nodes'][0]['id'], 'layer4_abs_2')

    def test_semantic_update_requeues_source_but_embedding_metadata_does_not(self):
        cache = Cache([node(x) for x in 'ab'])
        p = higher(cache, threshold=2)
        p.process('test')
        cache.cache['nodes']['a']['embedding_idx'] = 99
        self.assertFalse(p.process('test')['created_nodes'])
        cache.cache['nodes']['a']['content'] = 'A corrected factual memory'
        cache.batch_add_nodes([node('c')])
        created = p.process('test')['created_nodes']
        self.assertEqual(created[0]['id'], 'layer4_abs_2')
        lower_call = [c for c in p.extractor.abstract_cluster.call_args_list if c.kwargs['source_layer'] == 3][-1]
        self.assertEqual([n['id'] for n in lower_call.args[0]], ['a', 'c'])

    def test_missing_output_embedding_keeps_sources_pending(self):
        cache = Cache([node(x) for x in 'abcd'])
        def missing(nodes):
            cache.cache['nodes'].update({n['id']: {**n, 'embedding_idx': -1} for n in nodes})
        cache.batch_add_nodes = missing
        p = higher(cache)
        with self.assertRaisesRegex(RuntimeError, 'embeddings'):
            p.process('test')
        self.assertEqual(len(PendingAbstractionPool(cache, 'recursive_layer3', {}).pending(p._nodes_at_layer(3))), 4)

    def test_repaired_embedding_invalidates_no_cluster_attempt(self):
        cache = Cache([node(x) for x in 'ab'])
        pool = PendingAbstractionPool(cache, 'test', {})
        nodes = list(cache.cache['nodes'].values())
        pool.record_no_clusters(nodes)
        self.assertFalse(pool.ready(nodes, 2))
        nodes[0]['embedding_idx'] = 1
        self.assertTrue(pool.ready(nodes, 2))

    def test_existing_upper_pool_runs_even_when_layer3_is_below_threshold(self):
        cache = Cache([node('a'), node('layer4_abs_1', 4), node('layer4_abs_2', 4)])
        p = higher(cache, threshold=2)
        result = p.process('test')
        self.assertEqual(result['abstractions_by_layer'], {5: 1})
        self.assertEqual(p.extractor.abstract_cluster.call_args.kwargs['source_layer'], 4)

    def test_new_outputs_can_trigger_next_level_in_same_invocation(self):
        cache = Cache([node(x) for x in 'abcd'])
        p = higher(cache, threshold=2, grouping=lambda ns: [ns[i:i+2] for i in range(0, len(ns), 2)])
        self.assertEqual(p.process('test')['abstractions_by_layer'], {4: 2, 5: 1})

    def test_prompt_unshown_members_are_not_consumed_or_linked(self):
        cache = Cache([node(str(i)) for i in range(35)])
        p = higher(cache, threshold=30)
        result = p.process('test')
        self.assertEqual(len(result['created_edges']), 30)
        self.assertEqual(len(p.extractor.abstract_cluster.call_args.args[0]), 30)
        self.assertEqual(result['pending_by_layer']['3'], 5)

    def test_lower_pool_preserves_old_unclustered_and_failed_sources(self):
        cache = Cache([node(x, 2) for x in 'abcd'])
        p = lower(cache)
        p.clusterer.cluster_layer2_nodes.side_effect = lambda ns: [ns[:2]]
        p.analyze_patterns('test')
        cache.batch_add_nodes([node(x, 2) for x in 'ef'])
        p = lower(cache)  # Recreate the processor against checkpointed metadata.
        p.extractor.extract_patterns_from_cluster.return_value = {'error': 'temporary failure'}
        p.analyze_patterns('test')
        self.assertEqual([n['id'] for n in p._pool().pending(p._source_nodes())], list('cdef'))
        p.extractor.extract_patterns_from_cluster.return_value = {'event_cluster': {'description': 'Retry'}}
        result = p.analyze_patterns('test')
        self.assertEqual(result['created_nodes'][0]['id'], 'cluster_2')
        self.assertFalse(p.should_trigger_analysis('test'))

    def test_lower_unshown_states_stay_pending_and_state_only_input_is_allowed(self):
        cache = Cache([node(str(i), 2, 'state') for i in range(35)])
        p = lower(cache, threshold=20)
        p.analyze_patterns('test')
        self.assertEqual(len(p._pool().pending(p._source_nodes())), 25)
        self.assertEqual(len(p.cache.cache['edges']), 10)
        client = SimpleNamespace(call_llm=Mock(return_value=json.dumps({'event_cluster': {'description': 'State summary'}})))
        extractor = Layer3Extractor(client)
        result = extractor.extract_patterns_from_cluster([], [node('s', 2, 'state')], [])
        self.assertEqual(client.call_llm.call_count, 1)
        self.assertEqual(result['event_cluster']['description'], 'State summary')

    def test_fragment_variant_retains_unclustered_across_layer2_trigger_batches(self):
        cache = Cache([node(x, 0, 'fragment') for x in 'abcd'] + [node(str(i), 2) for i in range(4)])
        p = FragmentAbstractionProcessor(None, cache, layer2_threshold=4, min_cluster_size=2)
        p.clusterer = SimpleNamespace(similarity_threshold=.6, min_cluster_size=2,
            cluster_layer2_nodes=Mock(side_effect=lambda ns: [ns[:2]]))
        p.fragment_extractor = SimpleNamespace(extract_patterns_from_cluster=Mock(return_value={'event_cluster': {'description': 'Fragment summary'}}))
        p.analyze_patterns('test')
        cache.batch_add_nodes([node(x, 0, 'fragment') for x in 'ef'] + [node(str(i), 2) for i in range(4,8)])
        p.clusterer.cluster_layer2_nodes.side_effect = lambda ns: [ns]
        p.analyze_patterns('test')
        self.assertEqual([n['id'] for n in p.fragment_extractor.extract_patterns_from_cluster.call_args.args[0]], list('cdef'))

    def test_negative_embedding_index_cannot_join_cluster_using_last_vector(self):
        nodes = [node(x, 2) for x in 'abc']
        nodes[0]['embedding_idx'] = -1
        nodes[1]['embedding_idx'] = 0
        nodes[2]['embedding_idx'] = 1
        c = EventClusterer(SimpleNamespace(embeddings=np.array([[1.,0.],[1.,0.]])), .7, 2)
        result = c.cluster_layer2_nodes(nodes)
        self.assertEqual([[n['id'] for n in group] for group in result], [['b','c']])

    def test_large_retained_component_does_not_overflow_python_recursion(self):
        size=1050
        nodes=[{**node(str(i),2),'embedding_idx':i} for i in range(size)]
        cache=SimpleNamespace(embeddings=np.tile(np.array([[1.,0.]]),(size,1)))
        groups=EventClusterer(cache,.7,7).cluster_layer2_nodes(nodes)
        self.assertEqual([[n['id'] for n in g] for g in groups],[[str(i) for i in range(size)]])

    def test_real_cache_save_reload_keeps_successfully_consumed_sources(self):
        from core.infrastructure.cache import UnifiedCache
        embedding = [1.] + [0.] * 1535
        manager = SimpleNamespace(batch_get_embeddings=lambda texts: [embedding[:] for _ in texts])
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            cache = UnifiedCache(directory, 'pending_test', manager)
            cache.batch_add_nodes([node(x) for x in 'abcd'])
            higher(cache).process('test')
            cache.save()
            restored = UnifiedCache(directory, 'pending_test', manager)
            p = higher(restored)
            self.assertFalse(p.process('test')['created_nodes'])
            self.assertEqual(p.extractor.abstract_cluster.call_count, 0)

    def test_real_cache_lower_outputs_feed_recursive_pool_without_reconsuming(self):
        from core.infrastructure.cache import UnifiedCache
        embedding = [1.] + [0.] * 1535
        manager = SimpleNamespace(batch_get_embeddings=lambda texts: [embedding[:] for _ in texts])
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            cache=UnifiedCache(directory,'pipeline_test',manager)
            cache.batch_add_nodes([node(x,2) for x in 'ab'])
            low=lower(cache,threshold=2);high=higher(cache,threshold=2)
            first=low.analyze_patterns('test')
            self.assertFalse(high.process('test',first['created_nodes'],first['created_edges'])['created_nodes'])
            cache.batch_add_nodes([node(x,2) for x in 'cd'])
            second=low.analyze_patterns('test')
            self.assertEqual(high.process('test',second['created_nodes'],second['created_edges'])['abstractions_by_layer'],{4:1})
            cache.save()
            restored=UnifiedCache(directory,'pipeline_test',manager)
            self.assertFalse(lower(restored,2).should_trigger_analysis('test'))
            self.assertFalse(higher(restored,2).process('test')['created_nodes'])

    def test_fixed_build_uses_separate_output_and_namespace_from_old_trial(self):
        from experiment import run_locomo_adapted as runner
        fields=('OUTPUT','CACHE','PREFIX','PROFILE','PLAN','THRESHOLD_BUILD','PENDING_POOL_BUILD','RECURSIVE_PATTERN_BUILD')
        saved={k:getattr(runner,k) for k in fields}
        try:
            runner.configure_threshold_build(30)
            old_output,old_prefix=runner.OUTPUT,runner.PREFIX
            runner.configure_threshold_build(30,pending_pool=True)
            self.assertNotEqual(runner.OUTPUT,old_output)
            self.assertNotEqual(runner.PREFIX,old_prefix)
            self.assertIn('core/layer3/pending.py',runner.code_identity())
            pending_output,pending_prefix=runner.OUTPUT,runner.PREFIX
            runner.configure_threshold_build(30,recursive_patterns=True)
            self.assertNotEqual(runner.OUTPUT,pending_output)
            self.assertNotEqual(runner.PREFIX,pending_prefix)
            self.assertTrue(runner.PENDING_POOL_BUILD)
            self.assertIn('core/layer3/neo4j_storage.py',runner.code_identity())
        finally:
            for k,v in saved.items():setattr(runner,k,v)


class RecursivePatternTests(unittest.TestCase):
    def setUp(self):
        output=contextlib.redirect_stdout(io.StringIO());output.__enter__()
        self.addCleanup(output.__exit__,None,None,None)

    @staticmethod
    def extraction():
        return {'event_cluster':{'description':'Shared priorities','participants':['Alice']},
                'patterns':[{'description':'Usually plans jointly','person':'Alice','pattern_type':'planning'}],
                'preferences':[{'description':'Values shared activities','person':'Alice','category':'social'}],
                'behavior_rules':[{'description':'Considers others before deciding','person':'Alice','rule_type':'decision'}]}

    def test_lower_prompt_is_unchanged(self):
        prompt=build_pattern_analysis_prompt([{'content':'E'}],[{'content':'S'}],[{'content':'C'}])
        self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(),
                         '3bb0f25df3ee975e0fa6360520d025af4ac1056c42b6e05cbb95eb2916babee1')

    def test_shared_task_without_layer_or_progressive_abstraction_instructions(self):
        sources=[{**node(str(i)), 'person':'Alice'} for i in range(31)]
        prompt=build_abstraction_prompt(3,4,sources)
        self.assertEqual(prompt,build_abstraction_prompt(4,5,sources))
        self.assertNotIn('Layer',prompt)
        self.assertNotIn('more abstract',prompt)
        self.assertNotIn('summary of summaries',prompt)
        self.assertIn('person=Alice',prompt)
        self.assertIn('Patterns (recurring behaviors)',prompt)
        self.assertIn('"behavior_rules"',prompt)
        self.assertIn('id=29;',prompt)
        self.assertNotIn('id=30;',prompt)

    def test_extractor_keeps_all_categories_and_records_target_operation(self):
        client=SimpleNamespace(call_llm=Mock(return_value=json.dumps(self.extraction())))
        extractor=HigherLayerExtractor(client)
        result=extractor.abstract_cluster([node('a')],3,4)
        self.assertEqual(result,self.extraction())
        self.assertEqual(client.call_llm.call_args.kwargs['call_type'],'layer4_abstraction')

    def test_all_output_types_have_actual_source_supports_and_are_consumed_together(self):
        cache=Cache([node(str(i)) for i in range(8)]);p=higher(cache,threshold=8)
        p.extractor.abstract_cluster.return_value=self.extraction()
        result=p.process('test')
        self.assertEqual(result['outputs_by_type'],{'abstraction':1,'pattern':1,'preference':1,'behavior_rule':1})
        self.assertEqual(len(result['created_edges']),32)
        self.assertEqual(result['pending_by_layer']['3'],0)
        for n in result['created_nodes']:
            self.assertEqual(n['layer'],4)
            self.assertEqual({e['target'] for e in result['created_edges'] if e['source']==n['id']},{str(i) for i in range(8)})
        output_ids={n['id'] for n in result['created_nodes']}
        self.assertTrue(all(set(r['outputs'])==output_ids for r in cache.cache['metadata']['abstraction_pools_v1']['recursive_layer3']['consumed'].values()))

    def test_optional_categories_can_be_empty(self):
        cache=Cache([node(str(i)) for i in range(8)]);p=higher(cache,threshold=8)
        p.extractor.abstract_cluster.return_value={'event_cluster':{'description':'Only a supported summary'},'patterns':[],'preferences':[],'behavior_rules':[]}
        result=p.process('test')
        self.assertEqual(result['outputs_by_type'],{'abstraction':1})

    def test_output_budget_contracts_and_preserves_category_variety(self):
        cache=Cache([node(str(i)) for i in range(7)]);p=higher(cache,threshold=7)
        extraction=self.extraction()
        for category in ('patterns','preferences','behavior_rules'):
            extraction[category]=[{'description':f'{category} finding {i}','person':'Alice'} for i in range(10)]
        p.extractor.abstract_cluster.return_value=extraction
        result=p.process('test')
        self.assertEqual(len(result['created_nodes']),6)
        self.assertEqual(result['output_nodes_omitted'],25)
        self.assertEqual(set(result['outputs_by_type']),{'abstraction','pattern','preference','behavior_rule'})
        self.assertEqual(p.extractor.abstract_cluster.call_count,1)

    def test_multiple_outputs_recurse_and_still_contract(self):
        cache=Cache([node(str(i)) for i in range(8)]);p=higher(cache,threshold=4)
        p.extractor.abstract_cluster.return_value=self.extraction()
        result=p.process('test')
        self.assertEqual(result['abstractions_by_layer'],{4:4,5:3})
        self.assertEqual([c.kwargs['source_layer'] for c in p.extractor.abstract_cluster.call_args_list],[3,4])
        self.assertEqual(result['pending_by_layer']['4'],0)

    def test_partial_multi_output_cache_failure_does_not_consume_sources(self):
        cache=Cache([node(str(i)) for i in range(8)]);p=higher(cache,threshold=8)
        p.extractor.abstract_cluster.return_value=self.extraction()
        original=cache.batch_add_edges
        def fail(edges):
            original(edges[:1]);raise RuntimeError('partial multi-output write')
        cache.batch_add_edges=fail
        with self.assertRaisesRegex(RuntimeError,'multi-output'):
            p.process('test')
        self.assertEqual(set(cache.cache['nodes']),{str(i) for i in range(8)})
        self.assertFalse(cache.cache['edges'])
        self.assertFalse(cache.cache['metadata']['abstraction_pools_v1']['recursive_layer3']['consumed'])

    def test_person_and_type_survive_neo4j_storage_and_qa_display(self):
        from core.layer3.neo4j_storage import Layer3Neo4jStorage
        from core.search.answer import AnswerGenerator
        client=Mock();store=Layer3Neo4jStorage(client,'new_scope')
        n={**node('layer4_abs_2',4,'behavior_rule'),'person':'Alice','rule_type':'planning'}
        store.save_abstraction(n,'new_scope')
        query,params=client.execute_write.call_args.args
        self.assertIn('Layer4',query);self.assertEqual(params['person'],'Alice')
        self.assertEqual(params['type'],'behavior_rule');self.assertEqual(params['rule_type'],'planning')
        text=AnswerGenerator(None)._format_context({'layer4':[n]})
        self.assertIn('BEHAVIOR_RULE',text);self.assertIn('[person: Alice]',text)

    def test_real_cache_reload_preserves_multi_output_pool(self):
        from core.infrastructure.cache import UnifiedCache
        embedding=[1.]+[0.]*1535
        manager=SimpleNamespace(batch_get_embeddings=lambda texts:[embedding[:] for _ in texts])
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            cache=UnifiedCache(directory,'multi_output',manager);cache.batch_add_nodes([node(str(i)) for i in range(8)])
            p=higher(cache,threshold=8);p.extractor.abstract_cluster.return_value=self.extraction();p.process('test');cache.save()
            restored=UnifiedCache(directory,'multi_output',manager);again=higher(restored,threshold=8)
            self.assertFalse(again.process('test')['created_nodes'])
            self.assertEqual(len(again._nodes_at_layer(4)),4)
            self.assertEqual(again.extractor.abstract_cluster.call_count,0)


if __name__ == '__main__':
    unittest.main()
