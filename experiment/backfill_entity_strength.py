"""Backfill mention_count for layer-1 entity nodes on the DS v4 graph caches.

mention_count = number of distinct source fragments with a 'contains' edge to
the entity (provenance count). Backs up cache.json before editing and writes an
audit JSON. Does not touch Neo4j (QA recall reads cache.json).
"""
import json
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / 'experiment/results/strategy_sweep_20261105/locomo_dsv4_build_20261114/cache'


def main():
    audit = []
    for path in sorted(ROOT.glob('locomo_dsv4_t30_20261114_*/cache.json')):
        cache = json.loads(path.read_text())
        mentions = defaultdict(set)
        for edge in cache['edges'].values():
            if str(edge.get('type', '')).casefold() != 'contains':
                continue
            source, target = edge.get('source'), edge.get('target')
            if source and target:
                mentions[target].add(source)
        backup = path.with_suffix('.before_strength_backfill.json')
        if not backup.exists():
            shutil.copy2(path, backup)
        changed = 0
        total_mentions = 0
        top = []
        for node in cache['nodes'].values():
            if node.get('layer') != 1:
                continue
            count = len(mentions.get(node['id'], ()))
            node['mention_count'] = count
            total_mentions += count
            changed += 1
            top.append((node['id'], node.get('name', ''), count))
        path.write_text(json.dumps(cache, ensure_ascii=False))
        top.sort(key=lambda x: -x[2])
        audit.append({'namespace': cache['metadata']['namespace'],
                      'layer1_entities': changed,
                      'total_provenance_links': total_mentions,
                      'top_entities': top[:8]})
    out = ROOT / 'strength_backfill_audit.json'
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    for row in audit:
        print(row['namespace'], 'entities:', row['layer1_entities'],
              'links:', row['total_provenance_links'],
              'top:', row['top_entities'][:3])


if __name__ == '__main__':
    main()
