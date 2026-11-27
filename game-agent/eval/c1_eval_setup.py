# ===================== 1. Setup: harness + jam games in a writable folder, Chromium, Gemma =====================
# Inputs: the competition data; Models > Gemma 4 > Other > gemma-4-31b-it-qat-w4a16-ct > V2;
# Datasets > "GGA Open Jam Games Test Set" (alexchilton). Accelerator RTX Pro 6000. Internet off.
import contextlib, io, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

T0 = time.time()
INPUT = Path('/kaggle/input')
problems = []
# nvidia-smi is not always at /usr/bin (newer images), so search the PATH and fall back to torch.
smi = shutil.which('nvidia-smi') or next((p for p in ('/usr/bin/nvidia-smi', '/usr/local/nvidia/bin/nvidia-smi',
                                                      '/usr/local/bin/nvidia-smi') if Path(p).exists()), None)
gpu = subprocess.run([smi, '--query-gpu=name', '--format=csv,noheader'], capture_output=True,
                     text=True).stdout.strip() if smi else ''
if not gpu:
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''
    except Exception as e:
        print('torch GPU check failed:', e)
harness_file = next(INPUT.rglob('gga/protocol.py'), None)
kit_dir = next(INPUT.rglob('kit/wheels'), None)
games_tool = next(INPUT.rglob('tools/extra_games_score.py'), None)
weights_dir = next((p.parent for p in INPUT.rglob('*.safetensors')
                    if 'gemma-4-31b-it-qat-w4a16-ct' in str(p) and (p.parent / 'config.json').exists()), None)
print('GPU:', gpu or 'NONE')
if not gpu:
    problems.append('No GPU: Settings > Accelerator > "RTX Pro 6000".')
if harness_file is None or kit_dir is None:
    problems.append('Competition data missing: Add Input > Competitions > "Generalist Gaming Agent".')
if weights_dir is None:
    problems.append('Gemma missing: Add Input > Models > Gemma 4 > Other > gemma-4-31b-it-qat-w4a16-ct > V2.')
if games_tool is None:
    problems.append('Jam games missing: Add Input > Datasets > "GGA Open Jam Games Test Set" (alexchilton).')
if problems:
    raise RuntimeError('Fix these, then run again:\n- ' + '\n- '.join(problems))

harness, kit, games_ds = harness_file.parents[1], kit_dir.parent, games_tool.parents[1]

# The scoring script writes logs next to itself and the input folder is read-only: copy everything out.
WORK = Path('/tmp/gga_games')
shutil.rmtree(WORK, ignore_errors=True)
shutil.copytree(games_ds, WORK)
raw = WORK / 'data' / 'raw'
raw.mkdir(parents=True, exist_ok=True)
shutil.copytree(harness / 'gga', raw / 'gga')
for f in ['games.json', '__init__.py']:
    shutil.copy(harness / f, raw / f)

# Chromium installs while Gemma loads. The input folder drops executable bits, so the browsers are copied out.
chromium = subprocess.Popen(f'cp -r {kit}/browsers /tmp && chmod -R +x /tmp/browsers'
                            f' && dpkg -i {kit}/debs/*.deb > /dev/null 2>&1', shell=True)
subprocess.run(f'pip install -q --no-index --find-links {kit}/wheels playwright compressed-tensors',
               shell=True, check=True)
os.environ.update(PLAYWRIGHT_BROWSERS_PATH='/tmp/browsers', GGA_HEADLESS='1')
sys.path.insert(0, str(raw))                                  # gga.protocol for the agent cells

PIECE = 64 * 2**20
fds = [os.open(f, os.O_RDONLY) for f in sorted(weights_dir.glob('*.safetensors'))]
pieces = [(fd, off) for fd in fds for off in range(0, os.fstat(fd).st_size, PIECE)]
with ThreadPoolExecutor(16) as pool:
    reading = pool.map(lambda job: os.pread(job[0], PIECE, job[1]), pieces)
    import torch
    from compressed_tensors.offload import remove_dispatch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(weights_dir)
    list(reading)
for fd in fds:
    os.close(fd)
config = AutoConfig.from_pretrained(weights_dir)
config.quantization_config['dequantize'] = True
with contextlib.redirect_stderr(io.StringIO()):
    model = AutoModelForImageTextToText.from_pretrained(weights_dir, config=config, dtype=torch.bfloat16,
                                                        device_map='cuda')
remove_dispatch(model)
model.eval()
if chromium.wait():
    raise RuntimeError('Installing Chromium failed')
print(f'Setup done in {time.time() - T0:.0f} s | harness {harness} | games {games_ds} | Gemma {weights_dir}')
