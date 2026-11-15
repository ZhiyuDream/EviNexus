"""Layer3 abstraction grounded directly in raw conversation fragments."""

from typing import Dict, List, Any

from core.infrastructure import LLMClient
from .extractor import Layer3Extractor
from .processor import Layer3Processor
from .prompt import build_pattern_analysis_prompt


class FragmentAbstractionExtractor(Layer3Extractor):
    def extract_patterns_from_cluster(
        self,
        cluster_events: List[Dict[str, Any]],
        related_states: List[Dict[str, Any]] = None,
        related_contexts: List[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        try:
            if not cluster_events:
                return {"event_cluster": None, "patterns": [], "preferences": [],
                        "behavior_rules": []}
            prompt = build_pattern_analysis_prompt(cluster_events, [], [])
            prompt = prompt.replace(
                "Clustered Events (related events):",
                "Conversation Fragments (raw text; abstract directly from fragments):",
                1,
            )
            if self.token_tracker:
                response, usage = self.llm_client.call_llm(
                    prompt, provider=self.default_provider, return_usage=True,
                    call_type="layer3_fragment_abstraction",
                )
                self.token_tracker.record_llm_call(
                    "layer3_fragment_abstraction", usage, provider=self.default_provider)
            else:
                response = self.llm_client.call_llm(
                    prompt, provider=self.default_provider,
                    call_type="layer3_fragment_abstraction")
            result = self._parse_llm_response(response)
            result['source_event_ids'] = [node.get('id') for node in cluster_events]
            return result
        except Exception as error:
            print(f"❌ Fragment抽象提取失败: {error}")
            return {"event_cluster": None, "patterns": [], "preferences": [],
                    "behavior_rules": [], "error": str(error)}


class FragmentAbstractionProcessor(Layer3Processor):
    """Keep the Layer2 trigger/budget, but use Layer0 nodes as Layer3 evidence."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fragment_extractor = FragmentAbstractionExtractor(
            kwargs['llm_client'] if 'llm_client' in kwargs else args[0],
            token_tracker=kwargs.get('token_tracker'),
        )

    def _source_nodes(self):
        return [n for n in self.cache.cache['nodes'].values() if n.get('layer') == 0]

    def _pool(self):
        from .pending import PendingAbstractionPool
        return PendingAbstractionPool(self.cache, 'fragment_to_layer3', {
            'layer2_trigger': self.layer2_threshold,
            'similarity': self.clusterer.similarity_threshold,
            'min_cluster_size': self.clusterer.min_cluster_size})

    def _layer2_count(self):
        return sum(n.get('layer') == 2 for n in self.cache.cache['nodes'].values())

    def should_trigger_analysis(self, namespace: str) -> bool:
        pool = self._pool()
        pending = pool.pending(self._source_nodes())
        # This historical variant keeps its Layer2-based scheduling budget;
        # Fragment evidence itself uses the same retained pending-source pool.
        admission = self._layer2_count() - pool.state.get('last_layer2_trigger_count', 0)
        return (admission >= self.layer2_threshold or pool.state.get('retry_extraction', False)) and pool.ready(
            self._source_nodes(), self.clusterer.min_cluster_size)

    def analyze_patterns(self, namespace: str) -> Dict[str, Any]:
        stats = {'clusters_created': 0, 'patterns_created': 0,
                 'preferences_created': 0, 'rules_created': 0,
                 'created_nodes': [], 'created_edges': []}
        if not self.should_trigger_analysis(namespace):
            return stats
        pool = self._pool()
        pending = pool.pending(self._source_nodes())
        clusters = self.clusterer.cluster_layer2_nodes(pending)
        if not clusters:
            pool.record_no_clusters(pending)
        failed = False
        for cluster in clusters:
            extraction = self._clean_extraction(self.fragment_extractor.extract_patterns_from_cluster(cluster))
            if extraction is None:
                failed = True
                continue
            created = self._create_layer3_nodes(extraction, namespace, cluster)
            pool.commit(cluster, created['created_nodes'], created['created_edges'])
            for key in ('clusters_created', 'patterns_created', 'preferences_created', 'rules_created'):
                stats[key] += created[key]
            stats['created_nodes'].extend(created['created_nodes'])
            stats['created_edges'].extend(created['created_edges'])
        pool.state['last_layer2_trigger_count'] = self._layer2_count()
        pool.state['retry_extraction'] = failed
        stats['pending_nodes_remaining'] = len(pool.pending(self._source_nodes()))
        return stats
