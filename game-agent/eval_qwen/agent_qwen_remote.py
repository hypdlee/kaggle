# Agent file for offline scoring of the Qwen3.8-Flash-Next agent (GGA Agent 0.339+ lineage) on the jam games.
# The notebook runs the SGLang server once; every game runs in its own process, loads this file, and rebuilds the
# agent from the notebook's own cells (backend, agent, start step, routing) without launching a second server.
# Environment:
#   GGA_AGENT_DIR    folder with cell09.py, cell12.py, cell18.py, cell30.py (default /tmp/gga_qwen)
#   GGA_FLAGS        e.g. "START_PATIENCE_S=4.0" (module-level names only; unknown names are ignored)
#   GGA_JITTER_SEED  if set, each game starts with a seeded random wait of 0-1 s, so repeats take different paths
#   GGA_CALL_LOG     file that gets one line per model call: "<seconds> <ok|err>"
import hashlib, os, sys, time, urllib.request

_DIR = os.environ.get('GGA_AGENT_DIR', '/tmp/gga_qwen')
for _p in ('/kaggle/working', '/kaggle/working/o1'):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---- what cells 5 and 7 define, minus everything that starts processes ----
NOTEBOOK_START_TIME = time.time()
SERVED_MODEL_NAME = 'flashnext'
SERVED_MODEL_PORT = int(os.environ.get('GGA_FLASH_PORT', '8001'))
FLASH_URL = f'http://127.0.0.1:{SERVED_MODEL_PORT}'
FLASH_PROC = None
FLASH_ARGS = FLASH_ENV = None


def _flash_healthy(timeout=2.0):
    try:
        with urllib.request.urlopen(f'{FLASH_URL}/health', timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def launch_flash():
    return None


def show_log_tail(n=6000):
    pass


def _parse_flags(text):
    out = {}
    for item in (text or '').split(','):
        if '=' not in item:
            continue
        key, value = (s.strip() for s in item.split('=', 1))
        low = value.lower()
        if low in ('1', 'true', 'on', 'yes'):
            out[key] = True
        elif low in ('0', 'false', 'off', 'no'):
            out[key] = False
        else:
            try:
                out[key] = float(value) if '.' in value else int(value)
            except ValueError:
                out[key] = value
    return out


_FLAGS = _parse_flags(os.environ.get('GGA_FLAGS', ''))
for _name in ('cell09.py', 'cell12.py', 'cell18.py', 'cell30.py'):
    with open(os.path.join(_DIR, _name)) as _f:
        exec(compile(_f.read(), _name, 'exec'), globals())
    globals().update({k: v for k, v in _FLAGS.items() if k in globals()})   # flags win over each cell's defaults
APPLIED_FLAGS = {k: v for k, v in _FLAGS.items() if k in globals()}

# ---- one line per model call, for the notebook's call counts and latency ----
_CALL_LOG = os.environ.get('GGA_CALL_LOG')
if _CALL_LOG:
    _orig_generate = FlashNextBackend.generate

    def _logged_generate(self, *args, **kwargs):
        t0 = time.time()
        ok = 'err'
        try:
            out = _orig_generate(self, *args, **kwargs)
            ok = 'ok'
            return out
        finally:
            try:
                with open(_CALL_LOG, 'a') as f:
                    f.write(f'{time.time() - t0:.3f} {ok}\n')
            except OSError:
                pass

    FlashNextBackend.generate = _logged_generate

_RoutedAgent = Agent


class Agent(_RoutedAgent):
    """The notebook's routed agent; with GGA_JITTER_SEED, each game first waits a seeded 0-1 s."""

    def __init__(self):
        super().__init__()
        self._jit_seed = os.environ.get('GGA_JITTER_SEED', '')
        self._jit_last = float('inf')
        self._jit_until = 0.0

    def step(self, obs, tools):
        if self._jit_seed:
            elapsed = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
            if elapsed < self._jit_last:                         # a new game
                info = getattr(obs, 'info', None) or {}
                key = f"{self._jit_seed}|{info.get('description', '')[:200]}"
                self._jit_until = hashlib.sha256(key.encode()).digest()[0] / 255.0
            self._jit_last = elapsed
            if elapsed < self._jit_until:
                return Action('skip')
        return super().step(obs, tools)
