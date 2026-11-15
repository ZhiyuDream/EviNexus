"""QA-only experimental views; never persist changes to source caches or Neo4j."""
from contextlib import contextmanager, ExitStack
import hashlib
import json
import threading
from unittest.mock import patch


ABLATION_FLAGS = {'none': {}, 'layer3_only': {'QA_MAX_LAYER': '3'},
    'without_abstraction': {'QA_MAX_LAYER': '2'}, 'without_abstraction_edges': {},
    'without_fragment': {'QA_DISABLE_FRAGMENTS': 'true'},
    'no_fragment_hub': {'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true'},
    'fragments_only': {'QA_DISABLE_EXPANSION': 'true'},
    'no_expansion': {'QA_DISABLE_EXPANSION': 'true'},
    'no_fragment_hub_no_expansion': {'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true', 'QA_DISABLE_EXPANSION': 'true'}}


def ablation_flags(name):
    return dict(ABLATION_FLAGS[name])


class ViewAudit:
    def __init__(self, name):
        self.name = name
        self.lock = threading.Lock()
        self.cache_masks = {}
        self.path_queries = []

    def snapshot(self):
        with self.lock:
            return {'name': self.name, 'cache_masks': dict(self.cache_masks),
                'positive_path_queries': list(self.path_queries),
                'scope': 'Only the experiment process is patched. No cache saves or Neo4j writes.'}


@contextmanager
def apply_qa_ablation(name, audit=None):
    """Native layer masks, or retain abstract nodes while removing ALL incident edges.

    Native max-layer flags are applied by the existing driver. The edge view
    filters cache edges before the existing index-map rebuild, and inserts the
    equivalent predicate before min-distance ranking and limit in live paths.
    Zero-hop seed hydration remains unchanged: isolated abstract text is retained.
    """
    audit = audit or ViewAudit(name)
    if name == 'fragments_only':
        from core.infrastructure.cache import UnifiedCache
        original_cache = UnifiedCache.configure_qa_ablation

        def configure(cache, *args, **kwargs):
            original_nodes = cache.cache['nodes']
            original_edges = cache.cache['edges']
            hidden = {nid for nid, node in original_nodes.items() if node.get('layer', 0) != 0}
            removed = {eid for eid, edge in original_edges.items()
                if edge.get('source') in hidden or edge.get('target') in hidden}
            cache.cache['nodes'] = {nid: node for nid, node in original_nodes.items() if nid not in hidden}
            cache.cache['edges'] = {eid: edge for eid, edge in original_edges.items() if eid not in removed}
            result = original_cache(cache, *args, **kwargs)
            result['removed_nodes'] += len(hidden)
            result['removed_edges'] += len(removed)
            assert all(node.get('layer') == 0 for node in cache.cache['nodes'].values())
            with audit.lock:
                audit.cache_masks[cache.namespace] = {'source_nodes': len(original_nodes),
                    'removed_nodes': result['removed_nodes'], 'removed_edges': result['removed_edges'],
                    'retained_nodes': len(cache.cache['nodes']), 'retained_edges': len(cache.cache['edges']),
                    'removed_node_ids': sorted(hidden), 'removed_edge_ids': sorted(removed)}
            return result

        with patch.object(UnifiedCache, 'configure_qa_ablation', configure):
            yield audit
        return
    if name in ('no_fragment_hub', 'no_fragment_hub_no_expansion'):
        from core.infrastructure.neo4j_vector_search import Neo4jVectorSearch
        from core.search.qa_system import QASystem
        original_expand = Neo4jVectorSearch.expand_from_nodes
        original_record = QASystem._record_graph_query

        def expand(search, *args, **kwargs):
            kwargs['block_fragment_intermediate'] = True
            nodes = original_expand(search, *args, **kwargs)
            with audit.lock:
                audit.path_queries.append({'namespace': search.namespace,
                    'seed_ids': list(kwargs.get('node_ids', args[0] if args else [])),
                    'block_fragment_intermediate_forced': True,
                    'returned_neighbors': len(nodes),
                    'returned_fragments_beyond_one_hop': sum(
                        node.get('layer') == 0 and node.get('hops', 0) > 1 for node in nodes),
                    'fragment_endpoints_allowed_at_any_hop': True})
            return nodes

        def record(*args, **kwargs):
            kwargs['fragment_intermediate_blocked'] = True
            return original_record(*args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(Neo4jVectorSearch, 'expand_from_nodes', expand))
            stack.enter_context(patch.object(QASystem, '_record_graph_query', staticmethod(record)))
            yield audit
        return
    if name != 'without_abstraction_edges':
        yield audit
        return
    from core.infrastructure.cache import UnifiedCache
    from core.infrastructure.neo4j_client import Neo4jClient
    original_cache = UnifiedCache.configure_qa_ablation
    original_read = Neo4jClient.execute_read
    predicate = 'coalesce(n.layer, -1) < 3'
    marker = 'RETURN n.id AS id'

    def configure(cache, *args, **kwargs):
        nodes = cache.cache['nodes']
        high = {nid for nid, node in nodes.items() if node.get('layer', 0) >= 3}
        removed = {eid for eid, edge in cache.cache['edges'].items()
            if edge.get('source') in high or edge.get('target') in high}
        original_node_count = len(nodes)
        cache.cache['edges'] = {eid: edge for eid, edge in cache.cache['edges'].items() if eid not in removed}
        result = original_cache(cache, *args, **kwargs)
        assert result['removed_nodes'] == 0 and len(cache.cache['nodes']) == original_node_count
        result['removed_edges'] += len(removed)
        assert all(edge.get('source') not in high and edge.get('target') not in high
            for edge in cache.cache['edges'].values())
        with audit.lock:
            audit.cache_masks[cache.namespace] = {'source_nodes': original_node_count,
                'retained_abstract_nodes': len(high), 'removed_nodes': 0,
                'removed_edges': result['removed_edges'], 'retained_edges': len(cache.cache['edges']),
                'removed_edge_ids': sorted(removed)}
        return result

    def execute_read(client, query, parameters=None):
        # 逐跳BFS的discovery查询：注入层掩码，语义等价于原变长路径上的
        # ALL(qa_view_node IN nodes(path) WHERE layer < 3)（终点与途经点一并屏蔽）
        is_expansion = 'MATCH (f)' in query and marker in query
        if not is_expansion:
            return original_read(client, query, parameters)
        assert query.count(marker) == 1
        rewritten = query.replace(marker, 'AND ' + predicate + '\n                ' + marker)
        rows = original_read(client, rewritten, parameters)
        assert all((record.get('layer') if record.get('layer') is not None else -1) < 3
                   for record in rows)
        with audit.lock:
            audit.path_queries.append({'namespace': (parameters or {}).get('namespace'),
                'seed_ids': (parameters or {}).get('frontier'),
                'masked_before_min_distance_and_limit': True,
                'query_sha256': hashlib.sha256(rewritten.encode()).hexdigest(),
                'returned_neighbors': len(rows), 'returned_abstract_neighbors': 0})
        return rows

    with ExitStack() as stack:
        stack.enter_context(patch.object(UnifiedCache, 'configure_qa_ablation', configure))
        stack.enter_context(patch.object(Neo4jClient, 'execute_read', execute_read))
        yield audit
