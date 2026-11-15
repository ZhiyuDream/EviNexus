"""Validate BFS expand_from_nodes: equivalence with old variable-length query + hop timing."""
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))


def old_style_expand(client, namespace, node_ids, max_hops, limit):
    pattern = "-[*1..%d]-" % max_hops
    query = f"""
    MATCH (start {{namespace: $namespace}})
    WHERE start.id IN $node_ids
    MATCH path = (start){pattern}(connected {{namespace: $namespace}})
    WHERE NOT connected.id IN $node_ids
    WITH connected, min(length(path)) as hops
    ORDER BY hops ASC, connected.id ASC
    LIMIT $limit
    RETURN connected.id AS id, hops
    """
    return client.execute_read(query, {'namespace': namespace, 'node_ids': node_ids, 'limit': limit})


def main():
    from core.infrastructure.neo4j_client import Neo4jClient
    from core.infrastructure.neo4j_vector_search import Neo4jVectorSearch
    client = Neo4jClient()
    client.connect()
    ns = 'locomo_dsv4_t30_20261114_4'
    search = Neo4jVectorSearch(client, namespace=ns)

    seeds = [r['id'] for r in client.execute_read(
        "MATCH (n) WHERE n.namespace=$ns AND n.layer=2 RETURN n.id AS id LIMIT 10", {'ns': ns})]
    print('seeds:', len(seeds))

    # 1) 等价性：2跳、3跳，limit=50
    for hops in (2, 3):
        t0 = time.time()
        old_rows = old_style_expand(client, ns, seeds, hops, 50)
        t_old = time.time() - t0
        old_set = {(r['id'], r['hops']) for r in old_rows}
        t0 = time.time()
        new_rows = search.expand_from_nodes(seeds, max_hops=hops, limit=50)
        t_new = time.time() - t0
        new_set = {(r['id'], r.get('hops')) for r in new_rows if not r.get('is_initial')}
        print(f"{hops}跳: old {t_old:.2f}s ({len(old_set)}节点) | new {t_new:.2f}s ({len(new_set)}节点) | 集合相等={old_set == new_set}")

    # 2) 1-4跳性能（new），两种limit口径
    for limit in (50, 11214):
        for hops in (1, 2, 3, 4):
            t0 = time.time()
            rows = search.expand_from_nodes(seeds, max_hops=hops, limit=limit)
            dt = time.time() - t0
            print(f"new {hops}跳 limit={limit}: {dt*1000:.0f}ms, {len(rows)}节点")
    client.close()


if __name__ == '__main__':
    main()
