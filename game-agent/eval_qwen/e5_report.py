# ===================== E5. Report =====================
# norm  = (raw - idle) / (reference - idle) clipped to [0, 1], as eval1/eval2 (1.0 = as good as a weak reference).
# norm3 = the same ratio clipped to [0, 3] and divided by 3, so games past the reference still show differences.
# Variants whose names share a prefix before "_s<seed>" are seed repeats of one agent: their spread is the noise.
import re
import pandas as pd

df = pd.DataFrame(results)
if df.empty:
    print('No results.')
else:
    pd.set_option('display.width', 220)
    order = [v for v in VARIANTS if v in set(df.variant)]
    lines = []
    for col in ('norm', 'norm3'):
        table = df.pivot_table(index=['genre', 'game'], columns='variant', values=col, aggfunc='first')[order]
        print(f'Per game ({col}):')
        print(table.to_string(float_format=lambda x: f'{x:.2f}'))
        means = table.mean()
        print(f'\nMean over games ({col}):', {v: round(m, 3) for v, m in means.items()})
        groups = {}
        for v in order:
            groups.setdefault(re.sub(r'_s\d+$', '', v), []).append(v)
        for agent, vs in groups.items():
            m = means[vs]
            spread = f', seed spread {m.min():.3f} to {m.max():.3f} (sd {m.std(ddof=1):.3f})' if len(vs) > 1 else ''
            line = f'{col} {agent}: mean of {len(vs)} run(s) {m.mean():.3f}{spread}'
            print(line)
            lines.append(line)
        print()
    statuses = df.groupby('variant').status.value_counts().unstack(fill_value=0)
    print('Game statuses:\n' + statuses.to_string())
    with open('/kaggle/working/eval_results.md', 'w') as f:
        f.write('\n'.join(lines) + '\n\n' + statuses.to_string() + '\n')
    print('\nSaved /kaggle/working/eval_results.csv and eval_results.md')
