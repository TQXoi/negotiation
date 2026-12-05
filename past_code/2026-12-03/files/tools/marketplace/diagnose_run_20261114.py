"""Describe observable failure modes and actual completion costs; no hidden data."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


def rows(path):
    if path.exists():
        for line in path.read_text().splitlines():
            yield json.loads(line)


def diagnose(path):
    path = Path(path)
    actions = defaultdict(list)
    for row in rows(path/'actions.jsonl'):
        actions[row['customer']].append(row)
    decisions = defaultdict(list)
    for row in rows(path/'decisions.jsonl'):
        decisions[row['customer']].append(row)
    analytics = json.loads((path/'analytics.json').read_text()) if (path/'analytics.json').exists() else {}
    customers = []
    for result in analytics.get('customer_summaries', []):
        cid = result['customer_id']
        trace = actions[cid]
        last = trace[-1] if trace else {}
        decision = decisions[cid][-1] if decisions[cid] else {}
        customers.append(dict(**result,
            buyer_actions=len(trace),
            text_count=last.get('text_count'),
            contacts=last.get('contacts'),
            stopped_without_inquiry=bool(trace and last.get('text_count') == 0 and
                last['executed']['action_type'] == 'end_transaction' and not result['needs_met']),
            budget_modified_actions=sum(r['proposed'] != r['executed'] for r in trace),
            last_action=last.get('executed'), last_candidates=decision.get('candidates'),
            last_public_belief=decision.get('belief')))
    reasons = Counter()
    tokens = Counter()
    schema_calls = Counter()
    http_errors = 0
    calls = 0
    for row in rows(path/'raw_completions.jsonl'):
        calls += 1
        http_errors += row['status_code'] >= 400
        fmt = row['request'].get('response_format', {})
        schema_calls[fmt.get('json_schema', {}).get('name', 'unknown')] += 1
        try:
            response = json.loads(row['response'])
        except json.JSONDecodeError:
            reasons['non_json_response'] += 1
            continue
        for choice in response.get('choices', []):
            reasons[str(choice.get('finish_reason'))] += 1
        usage = response.get('usage') or {}
        for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']:
            tokens[key] += usage.get(key, 0) or 0
    return dict(customers=customers, raw_completion_calls=calls,
        http_errors=http_errors, finish_reasons=dict(reasons), tokens_including_retries=dict(tokens),
        calls_by_schema=dict(schema_calls),
        caveat='Observable diagnostics, not causal attribution. No raw log means unmeasured, not zero cost.',
        raw_logging_available=(path/'raw_completions.jsonl').exists())


if __name__ == '__main__':
    path = Path(sys.argv[1])
    (path/'diagnosis.json').write_text(json.dumps(diagnose(path), ensure_ascii=False, indent=2))
