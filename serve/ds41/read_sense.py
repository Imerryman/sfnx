"""Do the replies of an agent benchmark fit what was just read? python3 read_sense.py SET RUN_DIR/LABEL...        (SET: the conversations the run used, agent_set.py's)

The conversations are rebuilt from the set and the replies the run kept (LABEL.said.jsonl), without an engine. For each turn after a short read: is the
call a right one, does its file exist, does a read go on where the last answer said it ended ("[lines 40 to 47 of 300]" stands in the new rows and
nowhere else), and do the names and line numbers in the reply stand in the conversation. Short reads of 32 rows and fewer went through windows, the others in
bulk (FNX_DS41_BULK_LEAST=32). It finds a read that lost or garbled its text; it cannot find one that is merely a little off."""
import collections, json, re, sys
from pathlib import Path
sys.argv, args = sys.argv[:1], sys.argv[1:]
import agent_bench as ab
S = Path(args[0]); repo = json.loads((S / 'repo.json').read_text())
IDENT = re.compile(r'\b(?:[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|[\w./-]+\.(?:cpp|cuh?|hpp|py|md|sh|json|inc|toml))\b')
SPAN = re.compile(r'\[lines (\d+) to (\d+) of (\d+)\]')
total = collections.Counter(); odd = []
for run in args[1:]:
    d, label = run.rsplit('/', 1)
    said = [json.loads(l) for l in open(f'{d}/{label}.said.jsonl')]; rows = {(r['who'], r['seed']): r for r in map(json.loads, open(f'{d}/{label}.turns.jsonl'))}
    n = collections.Counter()
    for who in 'abc':
        mine = [x for x in said if x['who'] == who]
        if not mine: continue
        base = json.loads((S / f'{who}.json').read_text()); msgs = list(base['messages']); r = ab.Repo(repo); last = None
        text = [json.dumps(base['tools'])] + [(m.get('content') or '') + ' ' + (m.get('reasoning_content') or '') + ' ' + json.dumps(m.get('tool_calls') or '') for m in msgs]
        blob = '\n'.join(text)
        for k, x in enumerate(mine):
            row = rows.get((who, x['seed']), {})
            if 'error' in row or not row: continue
            short = k > 0 and row.get('new', 0) < 4000
            reply = x['thought'] + '\n' + x['said'] + '\n' + '\n'.join(c['function']['arguments'] for c in x['calls'])
            if short:
                how = 'windows' if row['new'] <= 32 else 'bulk'
                n[how, 'turns'] += 1
                if row.get('finish') == 'length': n[how, 'cut off'] += 1
                for c in x['calls']:
                    n[how, 'calls'] += 1
                    ok = ab.Client.right(c, base['tools']); n[how, 'calls right'] += ok
                    try: a = json.loads(c['function']['arguments'])
                    except ValueError: a = {}
                    p = str(a.get('path', '')).lstrip('./')
                    if c['function']['name'] == 'read_file':
                        n[how, 'files asked for'] += 1; n[how, 'files that exist'] += p in repo
                        if p not in repo: odd.append((label, who, k, how, 'no such file', p))
                        if last and last[0] == p and last[2] < last[3] and 'offset' in a:
                            n[how, 'reads going on in the same file'] += 1; at = int(a['offset'])
                            if at in (last[2], last[2] + 1): n[how, 'exactly where the last answer ended'] += 1
                            else: odd.append((label, who, k, how, f'offset {at} after lines {last[1]} to {last[2]} of {last[3]}', x['thought'][:200].replace('\n', ' ')))
                for s in SPAN.findall(x['thought'] + x['said']):   # a span it quotes
                    n[how, 'line spans quoted'] += 1; good = f'[lines {s[0]} to {s[1]} of {s[2]}]' in blob; n[how, 'of them really said'] += good
                    if not good: odd.append((label, who, k, how, 'quotes a span nobody gave', str(s)))
                for w in set(IDENT.findall(x['thought'] + ' ' + x['said'])):
                    n[how, 'names in the reply'] += 1; known = w in blob or w.split('/')[-1] in blob; n[how, 'names that stand in the conversation'] += known
                    if not known: n[how, 'of the others, in the repository'] += any(w in t for t in repo.values()) or any(f.endswith(w) for f in repo); odd.append((label, who, k, how, 'a name not in the conversation', w))
            ans = []
            last = None
            for c in x['calls'] if row.get('finish') == 'tool_calls' else []:
                t = r.answer(c['function']['name'], c['function']['arguments'], (base.get('caps') or [ab.CAP])[k % len(base.get('caps') or [1])])
                ans.append(t)
                if c['function']['name'] == 'read_file' and (m := SPAN.search(t)):
                    try: last = (str(json.loads(c['function']['arguments']).get('path', '')).lstrip('./'), *map(int, m.groups()))
                    except ValueError: pass
            blob += '\n' + reply + '\n' + '\n'.join(ans)
    print(f'{label}:'); total.update(n)
    for how in ('bulk', 'windows'): print('  ' + how + ': ' + ', '.join(f'{k[1]} {v}' for k, v in n.items() if k[0] == how))
print('all:'); [print('  ' + how + ': ' + ', '.join(f'{k[1]} {v}' for k, v in total.items() if k[0] == how)) for how in ('bulk', 'windows')]
print('what stands out:'); [print('  ', o) for o in odd[:60]]
