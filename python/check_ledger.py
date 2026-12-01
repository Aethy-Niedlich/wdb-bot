import json, collections

rows = [json.loads(line) for line in open('reference/smoke_ledger.jsonl')]
lens = [r['len'] for r in rows]
reasons = collections.Counter(r['reason'] for r in rows)
outcomes = collections.Counter(r['outcome'] for r in rows)

print(f"Total episodes: {len(rows)}")
print(f"Mean Len: {sum(lens)/len(lens):.4f}")
print(f"Reasons: {dict(reasons)}")
print(f"Outcomes: {dict(outcomes)}")
win_rate = outcomes['win'] / len(rows) if len(rows) > 0 else 0
print(f"Win%: {win_rate*100:.2f}%")
print(f"Reward sum: {sum(r['reward'] for r in rows):.1f}")
print(f"+100 count: {sum(1 for r in rows if r['reward'] == 100)}")
print(f"-10 count: {sum(1 for r in rows if r['reward'] == -10)}")