"""Local test of the eval notebook's Gemma server and remote agent, with a stand-in model."""
import importlib.util, io, os, sys, types, time
import pathlib; _R = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(_R / 'run1/tests/mock')); sys.path.insert(0, str(pathlib.Path(__file__).parent / 'stubs'))

import shutil, tempfile
_AGENTS = tempfile.mkdtemp()
shutil.copy(_R / 'run3/v2_agent_cell.py', os.path.join(_AGENTS, 'v2_cell.py'))
shutil.copy(_R / 'run3/v3_agent_cell.py', os.path.join(_AGENTS, 'v3_cell.py'))
shutil.copy(pathlib.Path(__file__).parents[1] / 'agent_remote.py', _AGENTS)
os.environ['GGA_AGENT_DIR'] = _AGENTS

from PIL import Image, ImageDraw

import numpy as np
class FakeInputs(dict):
    def to(self, dev): return self
class FakeProc:
    seen = []; reply = 'press_key","params":{"key":"Space"}}'
    def apply_chat_template(self, messages, add_generation_prompt=True):
        FakeProc.seen.append(messages); return 'PROMPT'
    def __call__(self, text, images, return_tensors):
        FakeProc.last_text, FakeProc.last_size = text, images[0].size; return FakeInputs(input_ids=np.zeros((1, 2)))
    def decode(self, toks, skip_special_tokens=True): return FakeProc.reply
class FakeModel:
    device = 'cpu'
    def generate(self, **kw): FakeModel.kw = kw; return np.zeros((1, 3))

NB = {'__name__': '__main__', 'model': FakeModel(), 'processor': FakeProc()}
exec(open(str(pathlib.Path(__file__).parents[1] / 'gemma_server.py')).read(), NB)

# --- a game process: load the agent file the way a harness would ---
os.environ['GGA_FLAGS'] = 'V3_ENABLE=1,PROBE_ENABLE=0,SCORE_ENABLE=1,CONTROLLERS_ENABLE=0,QUIET_HINT_S=99999.0,NOT_A_FLAG=3'
spec = importlib.util.spec_from_file_location('agent', os.path.join(_AGENTS, 'agent_remote.py'))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
print('applied flags:', mod.APPLIED_FLAGS)
assert mod.APPLIED_FLAGS == {'V3_ENABLE': True, 'PROBE_ENABLE': False, 'SCORE_ENABLE': True, 'CONTROLLERS_ENABLE': False, 'QUIET_HINT_S': 99999.0}
assert mod.V3_ENABLE is True and mod.PROBE_ENABLE is False

ag = mod.Agent()
assert ag.model == 'remote'
def jpeg(t):
    img = Image.new('RGB', (1600, 1000), (10, 10, 30)); d = ImageDraw.Draw(img)
    d.rectangle([100 + 30 * t, 500, 160 + 30 * t, 560], fill='green')
    b = io.BytesIO(); img.save(b, 'JPEG'); return b.getvalue()
acts = []
for i in range(40):
    o = types.SimpleNamespace(image=jpeg(i), elapsed_s=i * 0.2, last_action=None, frames=[],
                              info={'description': 'Shoot things for points.', 'controls': 'Arrow keys move, Space fires.', 'width': 1600, 'height': 1000})
    FakeProc.reply = '42' if i % 2 else 'press_key","params":{"key":"Space"}}'
    acts.append(ag.step(o, []))
tools = [a.tool for a in acts]
print('tools:', {t: tools.count(t) for t in set(tools)}, '| server:', NB['SERVER_STATS'])
assert NB['SERVER_STATS']['requests'] > 5 and NB['SERVER_STATS']['errors'] == 0
assert 'press_key' in tools
assert FakeProc.last_size[0] <= 768, FakeProc.last_size
assert FakeModel.kw['do_sample'] is False
sys_prompts = [m[0]['content'][0]['text'][:40] for m in FakeProc.seen]
assert any(s.startswith('You play a real-time') for s in sys_prompts) and any(s.startswith('You read numbers') for s in sys_prompts), set(sys_prompts)
print('score reads:', ag.stats.get('score_read'), '| probe steps:', ag.stats.get('probe', 0))
assert ag.stats.get('probe', 0) == 0 and ag.stats.get('score_read', 0) >= 1

# --- server down: the agent must fall back, never raise ---
NB['gemma_server'].shutdown(); NB['gemma_server'].server_close()
os.environ['GGA_GEMMA_PORT'] = '8799'
spec = importlib.util.spec_from_file_location('agent2', os.path.join(_AGENTS, 'agent_remote.py'))
m2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m2)
a2 = m2.Agent()
for i in range(15):
    o = types.SimpleNamespace(image=jpeg(i), elapsed_s=i * 0.2, last_action=None, frames=[],
                              info={'description': 'x', 'controls': 'Arrow keys.', 'width': 1600, 'height': 1000})
    a2.step(o, [])
print('server down -> errors counted:', a2.stats['error'], '| no exception raised')
print('EVAL CHAIN OK')
