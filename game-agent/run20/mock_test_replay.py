import io, os, sys, types, time, json, random
sys.path.insert(0, '/home/claude/gga/mock')
os.environ.update(GGA_AGENT_DIR=os.environ.get('DIR', '/tmp/gga_m'), GGA_FLASH_PORT='8999', GGA_FLAGS=os.environ.get('TF', ''))
from PIL import Image, ImageDraw
import numpy as np
g = {'__name__': 'agentfile'}
exec(compile(open('/home/claude/kaggle/game-agent/eval_qwen/agent_qwen_remote.py').read(), 'agent', 'exec'), g)
random.seed(int(os.environ.get('SEED', '1')))
CMDS = ['hold ArrowRight 300', 'tap Space', 'click 500 500', 'hold ArrowLeft 300', 'tap ArrowUp']
GOOD = os.environ.get('GOOD', 'Space')
stats = {'model_act': 0, 'plan': 0}
PLAN = 'SCREEN: a game\nSCORE: {s}\nSCOREBOX: 20 20 200 90\nLEARNED: x\nPLAN: play\nACT: tap Space'
class FakeManager:
    timing = g['FlashNextBackend'].timing
    def ready(self): return True
    def wait_until(self, *a): return True
    def generate(self, system, images, text, prefill, max_new, mode, *a, **k):
        if system is g['SYSTEM_ACT']:
            stats['model_act'] += 1; time.sleep(0.05)
            return random.choice(CMDS)
        stats['plan'] += 1
        return PLAN.format(s=score[0])
class FakeResp:
    def __init__(self, body): self.body = body
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def read(self):
        stats['plan'] += 1
        return json.dumps({'choices': [{'message': {'content': PLAN.format(s=score[0]), 'reasoning_content': ''}}]}).encode()
class FakeCoach:
    def generate(self, *a, **k):
        stats['plan'] += 1; time.sleep(1.0)
        return PLAN.format(s=score[0])
g['BACKGROUND_COACH'].client = FakeCoach()
base = FakeManager()
g['MANAGER'] = g['_ProxyManager'](base) if '_ProxyManager' in g else base
A = g['Agent']()
q = A.fallback.gemma if hasattr(A, 'fallback') else A
print(type(q).__name__, type(g['MANAGER']).__name__)
score = [0]
def frame(t):
    im = Image.new('RGB', (640, 360), (20, 30, 60)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 640, 60), fill=(0, 0, 0))
    d.text((20, 15), f'SCORE {score[0]:05d}', fill=(255, 255, 0))
    if os.environ.get('TIMER'): d.text((20, 30), f'TIME {int(t)}', fill=(255, 255, 255))
    x = int(100 + 60 * t) % 600; d.rectangle((x, 300, x + 30, 330), fill=(255, 255, 255))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=90); return b.getvalue()
info = {'description': 'Score points.', 'controls': 'Arrows, Space, mouse', 'width': 640, 'height': 360}
pending = []
for i in range(int(os.environ.get('STEPS', '600'))):
    t = i * 0.2
    # score lands 0.4 s after a scoring action
    while pending and pending[0] <= t:
        pending.pop(0); score[0] += 10
    act = A.step(types.SimpleNamespace(image=frame(t), frames=[], info=info, elapsed_s=t, last_action={'ok': True}), None)
    s = repr(act)
    if GOOD == 'all' or (GOOD != 'none' and GOOD in s):
        pending.append(t + 0.4)
print('final score', score[0], stats, 'replays', getattr(q, 'rp_replays', None))
if hasattr(q, 'rp_runs'):
    print('runs', dict(q.rp_runs)); print('hits', dict(q.rp_hits)); print('events', len(q.rp_events), 'box', q.rp_box)
