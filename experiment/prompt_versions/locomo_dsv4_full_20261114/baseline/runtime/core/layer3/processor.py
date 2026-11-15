"""
Layer3处理器

协调聚类、提取和存储的完整流程
"""

from typing import Dict, List, Any, Optional
from core.infrastructure import LLMClient, UnifiedCache
from core.infrastructure.neo4j_client import Neo4jClient
from .clustering import EventClusterer
from .extractor import Layer3Extractor
from .neo4j_storage import Layer3Neo4jStorage
from .pending import PendingAbstractionPool


class Layer3Processor:
    """Layer3处理器"""
    
    def __init__(
        self,
        llm_client: LLMClient,
        cache: UnifiedCache,
        neo4j_client: Optional[Neo4jClient] = None,
        namespace: str = "default",
        layer2_threshold: int = 60,  # 累积60个Layer2节点触发分析
        similarity_threshold: float = 0.6,
        min_cluster_size: int = 7,  # 最小cluster大小
        token_tracker=None
    ):
        self.clusterer = EventClusterer(
            cache, 
            similarity_threshold=similarity_threshold,
            min_cluster_size=min_cluster_size
        )
        self.extractor = Layer3Extractor(llm_client, token_tracker=token_tracker)
        # 使用Neo4jStorage替代文件存储
        if neo4j_client:
            self.storage = Layer3Neo4jStorage(neo4j_client, namespace)
        else:
            self.storage = None  # 如果没有Neo4j客户端，storage为None（数据将通过统一写入）
        self.cache = cache
        self.neo4j_client = neo4j_client
        self.namespace = namespace
        
        self.layer2_threshold = layer2_threshold
        
        # 计数器
        self.cluster_counter = 0
        self.pattern_counter = 0
        self.preference_counter = 0
        self.rule_counter = 0
    
    def _source_nodes(self):
        return [n for n in self.cache.cache['nodes'].values()
                if n.get('layer') == 2 and n.get('type') in ('event', 'state', 'context')]

    def _pool(self):
        return PendingAbstractionPool(self.cache, 'event_layer2_to3', {
            'threshold': self.layer2_threshold,
            'similarity': self.clusterer.similarity_threshold,
            'min_cluster_size': self.clusterer.min_cluster_size})

    def should_trigger_analysis(self, namespace: str) -> bool:
        nodes = self._source_nodes()
        pool = self._pool()
        print(f"  📊 Layer2待抽象节点: {len(pool.pending(nodes))}，触发阈值: {self.layer2_threshold}")
        return pool.ready(nodes, self.layer2_threshold)

    @staticmethod
    def _clean_extraction(extraction):
        if not isinstance(extraction, dict) or extraction.get('error'):
            return None
        clean = {}
        cluster = extraction.get('event_cluster')
        clean['event_cluster'] = cluster if isinstance(cluster, dict) and isinstance(cluster.get('description'), str) and cluster['description'].strip() else None
        for key in ('patterns', 'preferences', 'behavior_rules'):
            values = extraction.get(key)
            clean[key] = [n for n in (values if isinstance(values, list) else [])
                          if isinstance(n, dict) and isinstance(n.get('description'), str) and n['description'].strip()]
        return clean if clean['event_cluster'] or any(clean[k] for k in ('patterns', 'preferences', 'behavior_rules')) else None

    def analyze_patterns(self, namespace: str) -> Dict[str, Any]:
        stats = {'clusters_created': 0, 'patterns_created': 0,
                 'preferences_created': 0, 'rules_created': 0,
                 'created_nodes': [], 'created_edges': []}
        pool = self._pool()
        all_nodes = self._source_nodes()
        if not pool.ready(all_nodes, self.layer2_threshold):
            return stats
        pending = pool.pending(all_nodes)
        print(f"🧠 Layer2→3分析：待处理{len(pending)}个（包括以前未成簇节点）")
        clusters = self.clusterer.cluster_layer2_nodes(pending)
        if not clusters:
            pool.record_no_clusters(pending)
            return stats
        for cluster in clusters:
            events = [n for n in cluster if n.get('type') == 'event']
            states = [n for n in cluster if n.get('type') == 'state']
            contexts = [n for n in cluster if n.get('type') == 'context']
            extraction = self._clean_extraction(self.extractor.extract_patterns_from_cluster(events, states, contexts))
            if extraction is None:
                continue  # No output, malformed response or API failure: sources stay pending.
            # Match the extractor's actual prompt limits; unshown sources stay pending.
            shown = events + states[:10] + contexts[:10]
            created = self._create_layer3_nodes(extraction, namespace, shown)
            pool.commit(shown, created['created_nodes'], created['created_edges'])
            for key in ('clusters_created', 'patterns_created', 'preferences_created', 'rules_created'):
                stats[key] += created[key]
            stats['created_nodes'].extend(created['created_nodes'])
            stats['created_edges'].extend(created['created_edges'])
        stats['pending_nodes_remaining'] = len(pool.pending(self._source_nodes()))
        return stats

    def _create_layer3_nodes(
        self,
        extraction_result: Dict[str, Any],
        namespace: str,
        cluster_events: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        创建Layer3节点
        
        Args:
            extraction_result: LLM提取结果
            namespace: 命名空间
            cluster_events: 聚类的事件列表
        
        Returns:
            统计信息和创建的节点/边列表
        """
        stats = {
            'clusters_created': 0,
            'patterns_created': 0,
            'preferences_created': 0,
            'rules_created': 0,
            'created_nodes': [],  # 新增：返回创建的节点列表
            'created_edges': []   # 新增：返回创建的边列表
        }
        
        for prefix, attribute in (('cluster_', 'cluster_counter'), ('pattern_', 'pattern_counter'),
                                  ('preference_', 'preference_counter'), ('rule_', 'rule_counter')):
            existing = [int(nid[len(prefix):]) for nid, n in self.cache.cache['nodes'].items()
                        if n.get('layer') == 3 and nid.startswith(prefix) and nid[len(prefix):].isdigit()]
            setattr(self, attribute, max([getattr(self, attribute)] + existing))

        nodes_to_create = []
        edges_to_create = []
        
        # 1. 创建事件聚类节点
        current_cluster_id = None  # 初始化，供后续pattern/preference/behavior_rule连接使用
        event_cluster_data = extraction_result.get('event_cluster')
        if event_cluster_data:
            self.cluster_counter += 1
            cluster_id = f"cluster_{self.cluster_counter}"
            current_cluster_id = cluster_id  # 保存cluster_id，供后续pattern/preference/behavior_rule连接使用
            
            cluster_node = {
                "id": cluster_id,
                "type": "event_cluster",  # 新增：明确节点类型
                "content": event_cluster_data.get('description', ''),
                "cluster_type": event_cluster_data.get('cluster_type'),
                "participants": event_cluster_data.get('participants', []),
                "time_span": event_cluster_data.get('time_span'),
                "significance": event_cluster_data.get('significance'),
                "layer": 3,
                "active": True
            }
            
            nodes_to_create.append(cluster_node)
            stats['clusters_created'] += 1
            
            # 收集cluster → event的连接边（不再直接写入storage）
            for event in cluster_events:
                event_id = event.get('id')
                if event_id:
                    edges_to_create.append({
                        "id": f"cluster_event_{cluster_id}_{event_id}",
                        "source": cluster_id,
                        "target": event_id,
                        "type": "CONTAINS",
                        "layer": 3,
                        "active": True
                    })
        
        # 2. 创建模式节点
        for pattern_data in extraction_result.get('patterns', []):
            self.pattern_counter += 1
            pattern_id = f"pattern_{self.pattern_counter}"
            
            pattern_node = {
                "id": pattern_id,
                "type": "pattern",  # 新增：明确节点类型
                "person": pattern_data.get('person'),
                "pattern_type": pattern_data.get('pattern_type'),
                "content": pattern_data.get('description', ''),
                "layer": 3,
                "active": True
            }
            
            nodes_to_create.append(pattern_node)
            stats['patterns_created'] += 1
            
            # 收集pattern → person的连接边（不再直接写入storage）
            person_name = pattern_data.get('person')
            if person_name:
                # 注意：person可能是实体名称，需要找到对应的entity_id
                # 这里先创建边，entity_id会在memory.py中解析
                edges_to_create.append({
                    "id": f"pattern_person_{pattern_id}_{person_name}",
                    "source": pattern_id,
                    "target": person_name,  # 可能是名称，需要后续解析为entity_id
                    "type": "RELATED_TO",
                    "layer": 3,
                    "active": True
                })
            
            # 新增：event_cluster → pattern的连接边（通过cluster间接连接到event）
            if current_cluster_id:
                edges_to_create.append({
                    "id": f"cluster_pattern_{current_cluster_id}_{pattern_id}",
                    "source": current_cluster_id,
                    "target": pattern_id,
                    "type": "CONTAINS",
                    "layer": 3,
                    "active": True
                })
        
        # 3. 创建偏好节点
        for pref_data in extraction_result.get('preferences', []):
            self.preference_counter += 1
            pref_id = f"preference_{self.preference_counter}"
            
            pref_node = {
                "id": pref_id,
                "type": "preference",  # 新增：明确节点类型
                "person": pref_data.get('person'),
                "category": pref_data.get('category'),
                "content": pref_data.get('description', ''),
                "layer": 3,
                "active": True
            }
            
            nodes_to_create.append(pref_node)
            stats['preferences_created'] += 1
            
            # 收集preference → person的连接边（不再直接写入storage）
            person_name = pref_data.get('person')
            if person_name:
                edges_to_create.append({
                    "id": f"preference_person_{pref_id}_{person_name}",
                    "source": pref_id,
                    "target": person_name,  # 可能是名称，需要后续解析为entity_id
                    "type": "RELATED_TO",
                    "layer": 3,
                    "active": True
                })
            
            # 新增：event_cluster → preference的连接边（通过cluster间接连接到event）
            if current_cluster_id:
                edges_to_create.append({
                    "id": f"cluster_preference_{current_cluster_id}_{pref_id}",
                    "source": current_cluster_id,
                    "target": pref_id,
                    "type": "CONTAINS",
                    "layer": 3,
                    "active": True
                })
        
        # 4. 创建行为规则节点
        for rule_data in extraction_result.get('behavior_rules', []):
            self.rule_counter += 1
            rule_id = f"rule_{self.rule_counter}"
            
            rule_node = {
                "id": rule_id,
                "type": "behavior_rule",  # 新增：明确节点类型
                "person": rule_data.get('person'),
                "rule_type": rule_data.get('rule_type'),
                "content": rule_data.get('description', ''),
                "layer": 3,
                "active": True
            }
            
            nodes_to_create.append(rule_node)
            stats['rules_created'] += 1
            
            # 收集rule → person的连接边（不再直接写入storage）
            person_name = rule_data.get('person')
            if person_name:
                edges_to_create.append({
                    "id": f"rule_person_{rule_id}_{person_name}",
                    "source": rule_id,
                    "target": person_name,  # 可能是名称，需要后续解析为entity_id
                    "type": "RELATED_TO",
                    "layer": 3,
                    "active": True
                })
        
            # 新增：event_cluster → behavior_rule的连接边（通过cluster间接连接到event）
            if current_cluster_id:
                edges_to_create.append({
                    "id": f"cluster_rule_{current_cluster_id}_{rule_id}",
                    "source": current_cluster_id,
                    "target": rule_id,
                    "type": "CONTAINS",
                    "layer": 3,
                    "active": True
                })
        
        # 5. 不直接写入storage，而是返回节点和边列表（供memory.py统一处理）
        stats['created_nodes'] = nodes_to_create
        stats['created_edges'] = edges_to_create
        
        return stats

