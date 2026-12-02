"""Persist one extracted fragment and its source-linked records."""

from evinexus.fragment.neo4j_storage import FragmentNeo4jStorage
from evinexus.layer1.neo4j_storage import Layer1Neo4jStorage
from evinexus.layer2.neo4j_storage import Layer2Neo4jStorage
from .neo4j_vector_search import Neo4jVectorSearch


class GraphWriter:
    def __init__(self, db, namespace, cache):
        self.namespace = namespace
        self.cache = cache
        self.fragments = FragmentNeo4jStorage(db, namespace)
        self.entities = Layer1Neo4jStorage(db, namespace)
        self.events = Layer2Neo4jStorage(db, namespace)
        self.vectors = Neo4jVectorSearch(db, namespace)

    def write(self, nodes, edges, updated_entities):
        cache, ns = self.cache, self.namespace
        cache.batch_add_nodes(nodes)
        if edges:
            cache.batch_add_edges(edges)
        for node in nodes:
            if node["layer"] == 0:
                self.fragments.save_fragment(node, ns)
            elif node["layer"] == 1:
                self.entities.save_entity(node, ns)
            else:
                self.events.save_timeline_node(node, ns, node["type"])
        for node in [*nodes, *updated_entities]:
            saved = cache.cache["nodes"][node["id"]]
            position = saved.get("embedding_idx", -1)
            if position >= 0:
                self.vectors.set_node_embedding(node["id"], cache.embeddings[position])
        names = {n["name"]: n["id"] for n in nodes if n["layer"] == 1 and n.get("name")}
        for edge in edges:
            source, target, kind = edge["source"], edge["target"], edge["type"]
            if edge["layer"] == 1:
                source, target = names.get(source, source), names.get(target, target)
                if source.startswith("entity_") and target.startswith("entity_"):
                    self.entities.save_relationship(
                        {
                            "source": source,
                            "target": target,
                            "type": kind,
                            "layer": 1,
                            "content": edge.get("content", ""),
                            **edge.get("properties", {}),
                        },
                        ns,
                    )
            elif edge["layer"] == 2:
                self.events.create_structural_edge(source, target, kind, namespace=ns)
            elif source.startswith("fragment_"):
                self.events.create_fragment_connection_edge(source, target, kind, ns)
            else:
                self.entities.create_relationship(source, target, kind, edge.get("properties", {}))
