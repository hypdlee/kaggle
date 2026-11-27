# ===================== E3. Smoke check: one short game before the long run =====================
# Plays 'roads' for 20 s. Stops here, instead of hours later, if the scoring script cannot load the agent file or the
# agent never reaches the model server.
import os, subprocess, sys

def read_calls(path):
    try:
        rows = [line.split() for line in open(path) if line.strip()]
    except OSError:
        return 0, 0, 0.0
    oks = [float(t) for t, s in rows if s == 'ok']
    return len(rows), len(rows) - len(oks), (sum(oks) / len(oks) if oks else 0.0)

log = '/tmp/gga_qwen/calls_smoke.txt'
if os.path.exists(log):
    os.remove(log)
env = dict(EVAL_ENV, GGA_JITTER_SEED='0', GGA_CALL_LOG=log, GGA_FLAGS='')
smoke = subprocess.run([sys.executable, '-u', 'tools/extra_games_score.py', '--agent', '/tmp/gga_qwen/agent_qwen_remote.py',
                        '--jobs', '1', '--games', 'roads', '--minutes', '0.33', '--tag', 'smoke'],
                       cwd=WORK, env=env, capture_output=True, text=True)
print(smoke.stdout[-2000:])
calls, errs, mean_s = read_calls(log)
print(f'exit {smoke.returncode}, model calls {calls} (errors {errs}), mean model time {mean_s:.2f} s')
if smoke.returncode or calls == 0:
    print('stderr:', smoke.stderr[-4000:])
    raise RuntimeError('Smoke check failed: the agent did not run or never called the model. See the output above.')
print('Smoke check passed.')
