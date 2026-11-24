"""Reprice recorded Codex episodes without modifying original run artifacts.

python -m scripts.estimate_codex_costs outputs/scene16_codex/summary.json \
    --output outputs/codex_cost_estimates.json
"""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from navgpt.planner.runtimes.codex_pricing import estimate_codex_cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summaries', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    # Reject accidental overwrites of source summaries or their CSV siblings.
    destinations = {args.output.resolve(), args.output.with_suffix('.csv').resolve()}
    if any(p.resolve() in destinations for p in args.summaries):
        parser.error('output must not overwrite an input summary')
    rows = []
    for path in args.summaries:
        data = json.loads(path.read_text())
        if data.get('config', {}).get('planner_runtime') != 'codex':
            parser.error('not a Codex run: ' + str(path))
        for episode in data.get('episodes', []):
            usage = (episode.get('agent') or {}).get('usage') or {}
            estimate = estimate_codex_cost(usage)
            rows.append({
                'run_name': data.get('run_name', path.parent.name),
                'index': episode.get('index'), 'episode_id': episode.get('episode_id'),
                'source_summary': str(path),
                'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'usage': usage, 'cost_usd': estimate['total_usd'],
                'cost_estimate': estimate,
            })
    total = sum((Decimal(str(row['cost_usd'])) for row in rows if row['cost_usd'] is not None), Decimal(0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'episodes': rows, 'total_reported_usage_estimate_usd': float(total)}, ensure_ascii=False, indent=2) + '\n')
    token_fields = ['input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens', 'output_tokens']
    fields = ['run_name', 'index', 'episode_id', *token_fields, 'cost_usd', 'missing_usage_fields']
    with args.output.with_suffix('.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: row[k] for k in ['run_name', 'index', 'episode_id', 'cost_usd']},
                             **{k: row['usage'].get(k) for k in token_fields},
                             'missing_usage_fields': ','.join(row['cost_estimate']['missing_usage_fields'])})
    print(json.dumps({'episodes': len(rows), 'estimated_usd': float(total), 'report': str(args.output)}))


if __name__ == '__main__':
    main()
