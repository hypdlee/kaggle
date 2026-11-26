# Santa 2026 (Elf Calculator) toolkit

Needs Python 3.10+ and `pip install ortools` (only for `recomb`).

## Daily routine (keeps you at or above the public frontier)

1. Download fresh sources into `sources/`: your best submission, the newest version of
   public solution datasets (e.g. Asterios Panoras "santa-2026-elf-programs-and-experiments",
   tkm2261's frontier datasets, ZhuRunda's verified frontier CSV) and outputs of top public notebooks.
   Zips and .csv.gz are read directly.
2. Merge, keeping the shortest valid program per puzzle:
   `python santa.py merge puzzles.csv submission.csv sources/`
3. Always validate before submitting (one bad program rejects the whole file):
   `python santa.py validate puzzles.csv submission.csv`

## Recombination (finds wins nobody has published)

Puts every distinct near-best program for a puzzle into one value graph, adds every
`a op b = v` edge among the known values, then CP-SAT picks the smallest set of values that
still produces every target. The result is rescheduled into 48 registers and replayed.

```
python santa.py pool puzzles.csv pool.pkl sources/
python santa.py recomb puzzles.csv pool.pkl wins.jsonl --tl 60 --workers 8
python santa.py apply puzzles.csv submission.csv wins.jsonl submission_new.csv
python santa.py validate puzzles.csv submission_new.csv
```

It resumes where it stopped (`wins.jsonl.done`). To use more cores, run several shards
(`--shard 0/4`, `--shard 1/4`, ...) with fewer workers each. The more different lineages
are in `sources/`, the more it finds, so keep weaker independent solutions in the pool too.

## Where the score goes (public frontier)

| family | share of instructions | per target |
|---|---|---|
| independent (random targets, large starts) | ~36% | ~6.7-6.9 |
| mixed (half random, half structured) | ~28% | ~6.1 |
| shared (k * atom-product + c) | ~24% | ~4.1 |
| multiplicative (products of small atoms) | ~18% | ~3.4 |

Local moves (single-target rebuilds, one shared helper, window LNS with depth-5 meet-in-the-middle,
more registers) have all been measured at ~0 gain on the frontier. The leaders' ~2.6% edge most
likely comes from deeper search: rebuilding whole programs around smaller toolkits, with
depth-6 meet-in-the-middle per target (3+3 split), which is a GPU-sized job.

## Daily pipeline

`bash santa/daily.sh WORKDIR [RECOMB_MINUTES]` pulls every public GitHub mirror of the competition
(the known list in `repos.txt` plus repos updated in the last 4 days), merges them with any CSVs you
drop in `WORKDIR/extra/` (e.g. Kaggle datasets such as Asterios Panoras's `best_programs.csv`) and
earlier outputs in `WORKDIR/out/`, runs recombination on a rotating 1/24 of the puzzles (a different slice each hour), and writes
`WORKDIR/out/submission_<score>.csv` only after two independent replay checks pass
(`santa.py validate` and `verify2.py`).

This repository is public: commit code only, never submission CSVs or `wins.jsonl`.

## Hourly auto-submit on your own PC (WSL2 Ubuntu)

Your PC can reach Kaggle, so it also pulls the Kaggle-only sources (competition datasets and the
outputs of the best public notebooks), which the cloud runs cannot.

1. `git clone -b santa-2026 https://github.com/hypdlee/kaggle ~/kaggle`
2. `pip install --break-system-packages kaggle ortools` (or inside a venv)
3. Kaggle API token: kaggle.com > Settings > API > Create New Token, then
   `mkdir -p ~/.kaggle && mv /mnt/c/Users/<you>/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
4. Test one cycle without submitting: `python3 ~/kaggle/santa/auto.py --once --dry-run`
5. Run forever, one cycle per hour: `tmux new -s santa 'python3 ~/kaggle/santa/auto.py --loop'`
   (detach with Ctrl-b d; keep Windows from sleeping). Log: `~/santa_work/auto.log`.

It submits only when the new file passed both validators, re-checks it once more, and is strictly
better than your best submitted score on Kaggle; otherwise it skips. Update the code with
`git -C ~/kaggle pull` (the loop picks up changes on its next cycle).
