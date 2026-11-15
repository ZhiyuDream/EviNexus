"""Persistent source pools shared by the abstraction processors."""

import hashlib
import json


class PendingAbstractionPool:
    """Only sources represented by cached, nonempty outputs leave the pool.

    Cache metadata is saved with the graph at the existing build checkpoints.
    Semantic revisions allow an updated source ID to become eligible again.
    An unchanged pool without a qualifying cluster is not reclustered on every
    fragment; extraction failures remain retryable on the next invocation.
    """

    def __init__(self, cache, key, policy):
        self.cache = cache
        pools = cache.cache.setdefault('metadata', {}).setdefault('abstraction_pools_v1', {})
        self.state = pools.setdefault(key, {'consumed': {}})
        self.policy = policy

    @staticmethod
    def revision(node):
        ignored = {'embedding', 'embedding_idx', 'content_hash', 'similarity',
                   'score', 'hops', 'is_initial', '_cache_namespace'}
        data = {k: v for k, v in node.items() if k not in ignored}
        return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                         default=str).encode()).hexdigest()

    def pending(self, nodes):
        consumed = self.state['consumed']
        stored = self.cache.cache['nodes']
        return [n for n in nodes if not (
            n['id'] in consumed and consumed[n['id']]['revision'] == self.revision(n)
            and all(output in stored for output in consumed[n['id']]['outputs']))]

    def signature(self, nodes):
        values = sorted((n['id'], self.revision(n), n.get('embedding_idx')) for n in nodes)
        return hashlib.sha256(json.dumps([self.policy, values], sort_keys=True).encode()).hexdigest()

    def ready(self, nodes, threshold):
        pending = self.pending(nodes)
        return len(pending) >= threshold and self.signature(pending) != self.state.get('no_cluster_signature')

    def record_no_clusters(self, nodes):
        self.state['no_cluster_signature'] = self.signature(nodes)

    def commit(self, sources, nodes, edges):
        """Cache the outputs before consuming sources; roll back partial inserts."""
        if not nodes or any(not isinstance(n.get('content'), str) or not n['content'].strip() for n in nodes):
            raise ValueError('An abstraction must have nonempty output content')
        node_ids = {n['id'] for n in nodes}
        edge_ids = {e['id'] for e in edges}
        if node_ids & self.cache.cache['nodes'].keys() or edge_ids & self.cache.cache['edges'].keys():
            raise ValueError('Abstraction output IDs would overwrite existing graph data')
        try:
            self.cache.batch_add_nodes(nodes)
            self.cache.batch_add_edges(edges)
            if not node_ids <= self.cache.cache['nodes'].keys() or not edge_ids <= self.cache.cache['edges'].keys():
                raise RuntimeError('Abstraction outputs were not completely cached')
            if any(self.cache.cache['nodes'][nid].get('embedding_idx', -1) < 0 for nid in node_ids):
                raise RuntimeError('Abstraction output embeddings were not cached')
        except Exception:
            for key, ids in (('nodes', node_ids), ('edges', edge_ids)):
                for item_id in ids:
                    self.cache.cache[key].pop(item_id, None)
            for attr, ids in (('idx_to_node_id', node_ids), ('idx_to_edge_id', edge_ids)):
                mapping = getattr(self.cache, attr, {})
                for idx in list(mapping):
                    mapping[idx] = [value for value in mapping[idx] if value not in ids]
                    if not mapping[idx]:
                        del mapping[idx]
            raise
        outputs = sorted(node_ids)
        for source in sources:
            self.state['consumed'][source['id']] = {'revision': self.revision(source), 'outputs': outputs}
        self.state.pop('no_cluster_signature', None)
