# ===================== 4. Smoke check: one short game before the long run =====================
# Plays 'roads' for 20 s with the v2 settings. Stops the notebook here, instead of hours later, if the scoring
# script cannot load the agent or the agent never reaches Gemma.
import os, subprocess, sys

before = SERVER_STATS['requests']
env = dict(os.environ, GGA_FLAGS='V3_ENABLE=0', GGA_AGENT_DIR='/tmp/gga_agents', GGA_GEMMA_PORT=str(GEMMA_PORT))
smoke = subprocess.run([sys.executable, '-u', 'tools/extra_games_score.py', '--agent', '/tmp/gga_agents/agent_remote.py',
                        '--jobs', '1', '--games', 'roads', '--minutes', '0.33', '--tag', 'smoke'],
                       cwd=WORK, env=env, capture_output=True, text=True)
print(smoke.stdout[-2000:])
calls = SERVER_STATS['requests'] - before
print(f'exit {smoke.returncode}, Gemma calls during the smoke game: {calls}, server errors: {SERVER_STATS["errors"]}')
if smoke.returncode or calls == 0:
    print('stderr:', smoke.stderr[-3000:])
    raise RuntimeError('Smoke check failed: the agent did not run or never called Gemma. See the output above.')
print('Smoke check passed.')
