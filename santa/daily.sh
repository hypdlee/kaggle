#!/usr/bin/env bash
# Daily floor run: pull public GitHub mirrors, merge, recombine, validate twice.
# Usage: bash santa/daily.sh WORKDIR [RECOMB_MINUTES]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; W="${1:-$HOME/santa_work}"; MIN="${2:-45}"
mkdir -p "$W/mirrors" "$W/out"; cd "$W"
pip install --break-system-packages -q ortools >/dev/null 2>&1 || pip install -q ortools >/dev/null 2>&1
# 1. discover mirrors: known list + anything updated in the last 4 days
cp "$HERE/repos.txt" repos.txt
since=$(date -u -d '4 days ago' +%Y-%m-%d)
for q in "santa 2026" "santa-2026" "elf calculator" "santa2026" "elf calculator kaggle"; do
  gh search repos "$q" --limit 100 --updated ">$since" --json fullName --jq '.[].fullName' 2>/dev/null
done >> repos.txt
sort -u repos.txt -o repos.txt; grep -v '^hypdlee/' repos.txt > r && mv r repos.txt
echo "mirrors: $(wc -l < repos.txt)"
while read -r r; do
  d="mirrors/$(echo "$r" | tr / _)"
  if [ -d "$d/.git" ]; then timeout 120 git -C "$d" pull -q --depth 1 >/dev/null 2>&1
  else timeout 120 git clone -q --depth 1 "https://github.com/$r" "$d" >/dev/null 2>&1 || rm -rf "$d"; fi
done < repos.txt
# 2. official puzzles (identical copies live in several mirrors)
P=$(find -L mirrors extra -name puzzles.csv -size +300k 2>/dev/null | head -1); cp "$P" puzzles.csv
# 3. merge everything (mirrors + any extra CSVs dropped in $W/extra)
mkdir -p extra
python3 "$HERE/santa.py" merge puzzles.csv merged.csv mirrors extra out | tail -3
python3 "$HERE/santa.py" pool puzzles.csv pool.pkl mirrors extra out | tail -1
# 4. recombination on a rotating shard: 1/24 of the puzzles, a different slice each hour
day=$(( 10#$(date -u +%H) ))
timeout "$((MIN*60))" python3 "$HERE/santa.py" recomb puzzles.csv pool.pkl wins.jsonl --tl 15 --workers "$(nproc)" --shard "$day/24" | grep WIN
python3 "$HERE/santa.py" apply puzzles.csv merged.csv wins.jsonl best.csv 2>/dev/null || cp merged.csv best.csv
# 5. validate twice, name by score
python3 "$HERE/santa.py" validate puzzles.csv best.csv | tail -1
python3 "$HERE/verify2.py" puzzles.csv best.csv && {
  s=$(python3 "$HERE/verify2.py" puzzles.csv best.csv | awk '{print $NF}')
  cp best.csv "out/submission_$s.csv"; echo "READY out/submission_$s.csv"; }
