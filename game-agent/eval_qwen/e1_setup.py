# ===================== E1. Eval setup: jam games + harness in a writable folder, wait for the model =====================
# Runs after the notebook's own cells (server launch, agent, solvers). Extra input: Datasets > "GGA Open Jam Games
# Test Set" (alexchilton).
import json, os, shutil, subprocess, sys, time
os.makedirs('/tmp/gga_qwen', exist_ok=True)
from pathlib import Path

games_tool = next(Path('/kaggle/input').rglob('tools/extra_games_score.py'), None)
if games_tool is None:
    raise RuntimeError('Jam games missing: Add Input > Datasets > "GGA Open Jam Games Test Set" (alexchilton).')
games_ds = games_tool.parents[1]

# The scoring script writes logs next to itself and the input folder is read-only: copy everything out.
WORK = Path('/tmp/gga_games')
shutil.rmtree(WORK, ignore_errors=True)
shutil.copytree(games_ds, WORK)
raw = WORK / 'data' / 'raw'
raw.mkdir(parents=True, exist_ok=True)
shutil.copytree(harness / 'gga', raw / 'gga')
for f in ['games.json', '__init__.py']:
    shutil.copy(harness / f, raw / f)

# Same game environment as eval1/eval2: headless Chromium, no GGA_ROOT/GGA_SEED from the submission setup.
EVAL_ENV = {k: v for k, v in os.environ.items() if k not in ('GGA_ROOT', 'GGA_SEED')}
EVAL_ENV.update(GGA_HEADLESS='1', PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers', GGA_AGENT_DIR='/tmp/gga_qwen',
                GGA_FLASH_PORT=str(SERVED_MODEL_PORT))
if chromium.wait():
    raise RuntimeError('Installing Chromium failed')
if not MANAGER.wait_until(time.time() - NOTEBOOK_START_TIME + 30 * 60):
    show_log_tail()
    raise RuntimeError('Qwen3.8-Flash-Next did not come up within 30 min; see /kaggle/working/serve.log above.')
print(f'Eval setup done at notebook {time.time() - NOTEBOOK_START_TIME:.0f} s | games {games_ds} | model {MANAGER.state}')
