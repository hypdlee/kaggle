# ===================== 6. Report =====================
# Normalised as the host does: (raw - idle) / (reference - idle), clipped to [0, 1], with the dataset's idle and
# reference (a random or fixed-input agent over 2 min). 1.0 here means "as good as that weak reference", not good play.
import pandas as pd

df = pd.DataFrame(results)
if df.empty:
    print('No results.')
else:
    table = df.pivot_table(index=['genre', 'game'], columns='variant', values='norm', aggfunc='first')
    table = table[[v for v in VARIANTS if v in table.columns]]
    pd.set_option('display.width', 200)
    print('Per game (normalised):')
    print(table.to_string(float_format=lambda x: f'{x:.2f}'))
    print('\nPer genre (mean):')
    print(table.groupby(level='genre').mean().to_string(float_format=lambda x: f'{x:.2f}'))
    means = table.mean()
    zeros = (table.fillna(0) == 0).sum()
    print('\nMean over games:', {v: round(m, 3) for v, m in means.items()})
    print('Games at 0:', {v: int(z) for v, z in zeros.items()})
    base = table.columns[0]
    for v in table.columns[1:]:
        diff = (table[v] - table[base]).dropna()
        print(f'{v} vs {base}: mean {diff.mean():+.3f}, better on {(diff > 0.05).sum()}, '
              f'worse on {(diff < -0.05).sum()} of {len(diff)} games')
    try:
        body = table.to_markdown(floatfmt='.2f')
    except ImportError:                                       # tabulate is optional
        body = table.to_string(float_format=lambda x: f'{x:.2f}')
    with open('/kaggle/working/eval_results.md', 'w') as f:
        f.write(body + '\n\nMean: ' + str({v: round(m, 3) for v, m in means.items()}))
    print('\nSaved /kaggle/working/eval_results.csv and eval_results.md')
