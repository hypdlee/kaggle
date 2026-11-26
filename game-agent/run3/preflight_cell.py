# ===================== 0. Preflight: GPU and inputs (takes 1 second) =====================
# Importing a notebook file does not carry its accelerator or inputs. This cell stops your own run at once, with the
# fix, if any of them is missing; it never stops the competition rerun.
import os, subprocess
from pathlib import Path

root = Path('/kaggle/input')
problems = []
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip() if Path('/usr/bin/nvidia-smi').exists() else ''
print('GPU:', gpu or 'NONE')
if not gpu:
    problems.append('No GPU. Right panel > Settings > Accelerator > "RTX Pro 6000".')
if not any(root.rglob('gga/protocol.py')):
    problems.append('Competition data missing. Add Input > Competitions > "Generalist Gaming Agent" > Add.')
if not any('gemma-4-31b-it-qat-w4a16-ct' in str(p) for p in root.rglob('*.safetensors')):
    problems.append('Gemma weights missing. Add Input > Models > Gemma 4 > framework "Other" > '
                    '"gemma-4-31b-it-qat-w4a16-ct" > V2 > Add.')
if not any(root.rglob('solvers/dispatch.py')):
    problems.append('Sample-game solvers missing. Add Input > Notebooks > "GGA Public Solver" (Tong Hui Kang) > Add.')
print('Inputs attached:', sorted({'/'.join(p.relative_to(root).parts[:3]) for p in root.glob('*/*/*')}) or 'NONE')
if problems and not os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    raise RuntimeError('Fix these, then Save & Run All again:\n- ' + '\n- '.join(problems))
print('Preflight OK.' if not problems else 'Preflight problems (competition rerun, continuing): ' + '; '.join(problems))
