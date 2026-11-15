"""
递归高层抽象处理器

Layer N（N>=3）待处理池达到阈值后，聚类并抽象出 Layer N+1 节点，
未成簇和抽象失败的节点保留；各层独立检查，并递归处理新生成的上层节点。
每簇可输出摘要、模式、偏好和规则；输出总数须少于实际输入数，
保持逐层收缩，无需硬性层数上限。
"""

from typing import Dict, List, Any, Optional
from core.infrastructure import LLMClient, UnifiedCache
from core.infrastructure.neo4j_client import Neo4jClient
from .clustering import EventClusterer
from .higher_extractor import HigherLayerExtractor
from .pending import PendingAbstractionPool
from .processor import Layer3Processor


class HigherLayerProcessor:
    """递归高层抽象处理器（N>=3 -> N+1）"""

    def __init__(
        self,
        llm_client: LLMClient,
        cache: UnifiedCache,
        neo4j_client: Optional[Neo4jClient] = None,
        namespace: str = "default",
        abstraction_threshold: int = 60,  # 与 layer2->3 相同的触发标准
        similarity_threshold: float = 0.6,
        min_cluster_size: int = 7,
        default_provider: str = "openai",
        token_tracker=None
    ):
        self.cache = cache
        self.namespace = namespace
        self.abstraction_threshold = abstraction_threshold
        self.min_cluster_size = min_cluster_size

        self.clusterer = EventClusterer(
            cache,
            similarity_threshold=similarity_threshold,
            min_cluster_size=min_cluster_size
        )
        self.extractor = HigherLayerExtractor(
            llm_client,
            token_tracker=token_tracker,
            default_provider=default_provider
        )

        # 按层独立计数器，用于生成节点ID
        self.counters: Dict[int, int] = {}

    def _nodes_at_layer(self, layer: int) -> List[Dict[str, Any]]:
        """获取cache中指定层的所有节点"""
        return [
            node for node in self.cache.cache['nodes'].values()
            if node.get('layer') == layer
        ]

    def _init_counter(self, layer: int) -> None:
        """根据cache中已有的同层抽象节点初始化计数器，避免ID冲突"""
        if layer in self.counters:
            return
        prefix = f"layer{layer}_abs_"
        existing = [
            n for n in self._nodes_at_layer(layer)
            if str(n.get('id', '')).startswith(prefix)
        ]
        max_idx = 0
        for node in existing:
            try:
                max_idx = max(max_idx, int(str(node.get('id')).rsplit('_', 1)[1]))
            except (ValueError, IndexError):
                continue
        self.counters[layer] = max_idx

    def _create_nodes(self, extraction, sources, layer):
        """Keep the shared extraction types and evidence, with finite recursion."""
        if len(sources) < 2:
            raise ValueError('Common-pattern extraction needs at least two inputs')
        root = extraction['event_cluster']
        candidates = [('abstraction', root)] if root else []
        categories = [('pattern', extraction['patterns']),
                      ('preference', extraction['preferences']),
                      ('behavior_rule', extraction['behavior_rules'])]
        # Interleave optional categories so a long pattern list cannot exclude
        # preferences/rules when the contraction budget is reached.
        for index in range(max([0] + [len(items) for _, items in categories])):
            candidates.extend((kind, items[index]) for kind, items in categories if index < len(items))
        unique = []
        seen = set()
        for kind, data in candidates:
            key = (str(data.get('person', '')).casefold(), data['description'].strip().casefold())
            if key not in seen:
                seen.add(key)
                unique.append((kind, data))
        # Multi-output extraction must not reproduce more items at every level.
        # The cap is a storage budget, not a prompt about abstraction levels.
        budget = len(sources) - 1
        selected = unique[:budget]
        omitted = len(candidates) - len(selected)
        nodes, edges = [], []
        self._init_counter(layer)
        for kind, data in selected:
            self.counters[layer] += 1
            nid = f'layer{layer}_abs_{self.counters[layer]}'
            node = {k: data[k] for k in ('person', 'participants', 'time_span', 'significance',
                                        'cluster_type', 'pattern_type', 'category', 'rule_type')
                    if data.get(k) is not None}
            node.update(id=nid, type=kind, content=data['description'], layer=layer, active=True)
            nodes.append(node)
            edges.extend({'id': f"{nid}_contains_{child['id']}", 'source': nid,
                          'target': child['id'], 'type': 'CONTAINS', 'layer': layer, 'active': True}
                         for child in sources)
        return nodes, edges, omitted

    def process(
        self,
        namespace: str,
        pending_nodes: Optional[List[Dict[str, Any]]] = None,
        pending_edges: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        从 Layer3 开始向上递归抽象

        Args:
            namespace: 命名空间
            pending_nodes: 本批次刚创建、尚未写入cache的节点（如本批的layer3节点）
            pending_edges: 本批次刚创建、尚未写入cache的边

        Returns:
            {'created_nodes': [...], 'created_edges': [...],
             'abstractions_by_layer': {layer: count}}
        """
        stats = {
            'created_nodes': [],
            'created_edges': [],
            'abstractions_by_layer': {},
            'outputs_by_type': {},
            'output_nodes_omitted': 0,
            'candidate_groups_by_layer': {}
        }

        # 先把本批次pending的节点/边写入cache（生成embedding），使它们参与统计与聚类
        if pending_nodes:
            changed = [n for n in pending_nodes if n['id'] not in self.cache.cache['nodes']
                       or PendingAbstractionPool.revision(n) != PendingAbstractionPool.revision(self.cache.cache['nodes'][n['id']])]
            self.cache.batch_add_nodes(changed)
        if pending_edges:
            self.cache.batch_add_edges([e for e in pending_edges if e['id'] not in self.cache.cache['edges']])

        layer = 3
        # Check every existing level, even if a lower level is below threshold.
        while layer <= max([3] + [int(n.get('layer', 0)) for n in self.cache.cache['nodes'].values()]):
            nodes = self._nodes_at_layer(layer)
            pool = PendingAbstractionPool(self.cache, f'recursive_layer{layer}', {
                'threshold': self.abstraction_threshold,
                'similarity': self.clusterer.similarity_threshold,
                'min_cluster_size': self.min_cluster_size})
            if not pool.ready(nodes, self.abstraction_threshold):
                layer += 1
                continue
            candidates = pool.pending(nodes)
            print(f"🧠 Layer{layer}→{layer+1}：待抽象{len(candidates)}个（阈值{self.abstraction_threshold}）")
            clusters = self.clusterer.cluster_layer2_nodes(candidates)
            stats['candidate_groups_by_layer'][layer] = len(clusters)
            if not clusters:
                pool.record_no_clusters(candidates)
                layer += 1
                continue
            for cluster in clusters:
                # The current prompt displays at most30 items. Never consume or
                # attach evidence edges to members the extractor did not see.
                shown = cluster[:30]
                if len(shown) < max(2, self.min_cluster_size):
                    continue
                extraction = Layer3Processor._clean_extraction(
                    self.extractor.abstract_cluster(shown, source_layer=layer, target_layer=layer+1))
                if extraction is None:
                    continue
                nodes_created, edges, omitted = self._create_nodes(extraction, shown, layer+1)
                pool.commit(shown, nodes_created, edges)
                stats['created_nodes'].extend(nodes_created)
                stats['created_edges'].extend(edges)
                stats['abstractions_by_layer'][layer+1] = stats['abstractions_by_layer'].get(layer+1, 0) + len(nodes_created)
                stats['output_nodes_omitted'] += omitted
                for node in nodes_created:
                    stats['outputs_by_type'][node['type']] = stats['outputs_by_type'].get(node['type'], 0) + 1
                if omitted:
                    print(f'  ℹ️ Layer{layer+1}移除重复或超过输入收缩预算的输出{omitted}项；保留{len(nodes_created)}项')
            layer += 1
        stats['pending_by_layer'] = {
            str(layer): len(PendingAbstractionPool(self.cache, f'recursive_layer{layer}', {}).pending(self._nodes_at_layer(layer)))
            for layer in range(3, max([3] + [int(n.get('layer', 0)) for n in self.cache.cache['nodes'].values()]) + 1)}
        return stats
