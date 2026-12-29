"""Local-only lexical retrieval over downloaded public papers and citation titles.

For a restricted, explicitly flagged comparison. This has no network transport.
It does not establish global novelty or supply additional paper abstracts.
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re

from scripts.coverage import write_status


def terms(text):
    stop = {'than','using','that','with','into','through','from','under','based','across'}
    return {w for w in re.findall(r'[a-z0-9]+', text.lower()) if len(w)>3 and w not in stop}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queries', required=True)
    parser.add_argument('--window-months', required=True, type=int)
    parser.add_argument('--window-min-months', default=0, type=int)
    parser.add_argument('--max-results', type=int, default=0)
    parser.add_argument('--max-per-query', type=int, default=50)
    parser.add_argument('--out', required=True)
    parser.add_argument('--as-of', default='')
    args = parser.parse_args()
    queries = json.loads(args.queries)
    root = Path(os.environ['IDEASPARK_LOCAL_CORPUS'])
    load = lambda name: json.loads((root / name).read_text(encoding='utf-8'))
    docs = load('phase0/lit_results.json')
    clean = lambda t: ' '.join(re.findall(r'\w+', t.lower()))[:80]
    seen = {clean(p['title']) for p in docs}
    for ref in load('context/public_bibliography.json'):
        if clean(ref['title']) in seen:
            continue
        seen.add(clean(ref['title']))
        docs.append(dict(title=ref['title'], title_norm=clean(ref['title']),year=int(ref['year']),
                         source='public-title-only', source_id=ref['url'],paper_url=ref['url'],abstract=''))
    now = datetime.now(timezone.utc).date()
    low = (now - timedelta(days=30*args.window_months)).year
    high = (now - timedelta(days=30*args.window_min_months)).year
    hits = []
    for doc in docs:
        if not low <= int(doc.get('year') or 0) <= high:
            continue
        words = terms(doc['title'] + ' ' + (doc.get('abstract') or ''))
        matches = []
        for query in queries:
            keys = terms(query)
            n = sum(any(token.startswith(k) or k.startswith(token) for token in words) for k in keys)
            if n >= min(len(keys), 2) and n > 0:
                matches.append(query)
        if matches:
            hits.append({**doc, 'from_query':matches, 'snapshot_only':True})
    dest = Path(args.out)
    dest.write_text(json.dumps(hits, ensure_ascii=False, indent=1), encoding='utf-8')
    write_status(dest, len(queries), [], local_snapshot=True, corpus_size=len(docs))
    print(f'Local only. {len(docs)} distinct records, {len(hits)} lexical matches. '
          'Year-granularity windows. No external novelty search.')


if __name__ == '__main__':
    main()
