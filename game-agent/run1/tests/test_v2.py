"""Mock-harness tests for the v2 hidden-game agent."""
import io, sys, time, types
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'tests' / 'mock'))
ns = {'__name__': 'v2cell'}
exec(compile((HERE / 'v2_hidden_game_cell.py').read_text(), 'v2_agent.py', 'exec'), ns)
Agent, Action, Controls = ns['Agent'], ns['Action'], ns['Controls']
W, H = 640, 480
CTRL = 'Arrow keys to move, Space to jump. Press Enter to start.'


def jpeg(kind, t=0):
    img = Image.new('RGB', (W, H), (20, 20, 40))
    d = ImageDraw.Draw(img)
    if kind == 'menu':
        d.rectangle([220, 180, 420, 240], fill=(200, 60, 60)); d.rectangle([220, 260, 420, 320], fill=(60, 60, 200))
    elif kind == 'play':
        x = 50 + (t * 37) % 500
        d.rectangle([x, 300, x + 60, 360], fill=(60, 220, 60)); d.rectangle([0, 420, W, H], fill=(120, 80, 40))
    elif kind == 'grid':                       # turn-based: one small tile moves only when a key is pressed
        d.rectangle([0, 420, W, H], fill=(120, 80, 40)); d.rectangle([100 + 8 * t, 100, 108 + 8 * t, 108], fill='white')
    elif kind == 'frozen':
        d.rectangle([100, 100, 160, 160], fill=(220, 220, 60)); d.rectangle([0, 420, W, H], fill=(120, 80, 40))
    b = io.BytesIO(); img.save(b, 'JPEG', quality=85); return b.getvalue()


def obs(kind, elapsed, t=0, last_action=None, controls=CTRL, desc='Collect coins.'):
    return types.SimpleNamespace(image=jpeg(kind, t), elapsed_s=elapsed, last_action=last_action,
                                 info={'description': desc, 'controls': controls, 'width': W, 'height': H})


def valid(a):
    assert isinstance(a, Action), a
    assert a.tool in {'click', 'move', 'press_key', 'sequence', 'skip'}, a
    p = a.params or {}
    for tgt in [p, *p.get('steps', [])]:
        if 'x' in tgt:
            assert 0 <= tgt['x'] < W and 0 <= tgt['y'] < H, a
    return a


# 1. heuristic path: title screen -> start step -> play -> frozen -> breaker with back-off
ns['model'] = ns['processor'] = None
ag = Agent(); t = 0.0
acts = []
for i in range(15):
    acts.append(valid(ag.step(obs('menu', t), []))); t += 0.2
assert acts[0].tool == 'skip', 'first second only watches'
starts = [a for a in acts if a.tool != 'skip']
assert starts and starts[0].tool == 'press_key' and starts[0].params['key'] == 'Enter', starts[:2]
for i in range(20):
    valid(ag.step(obs('play', t, t=i), [])); t += 0.2
assert not ag.on_menu and ag.worked == 'press Enter', ag.worked
f0 = ag.stats['force']
for i in range(150):                           # 30 s frozen
    valid(ag.step(obs('frozen', t), [])); t += 0.2
forced = ag.stats['force'] - f0
assert 6 <= forced <= 9, forced                # 6 fast probes (8-14 s) then one every 10 s
print('frozen 30 s ->', forced, 'forced inputs (burst then back-off)')

# 2. turn-based grid: a one-tile move is a change, not "frozen"
ag = Agent(); t = 0.0
for i in range(10):
    valid(ag.step(obs('grid', t, t=0), [])); t += 0.2     # still at the start
for i in range(60):
    valid(ag.step(obs('grid', t, t=i // 5), [])); t += 0.2  # tile moves every 1 s
assert ag.stats['force'] == 0, 'small moves count as progress'
print('grid game: no false freezes')

# 3. new game detected by a brief change even if the clock does not drop
g = ag.game
valid(ag.step(obs('play', t + 0.2, desc='Another game.'), []))
assert ag.game == g + 1

# 4. Gemma path with a fake model: parsing, clicks macro, history feedback, refusal
replies = iter(['{"tool":"clicks","params":{"x":500,"y":500,"n":8}}',
                '{"tool":"press_key","params":{"key":"Space"}}',
                '{"tool":"clicks","params":{"x":500,"y":500,"n":99}}',
                'garbage',
                '{"tool":"move","params":{"x":-5,"y":5000}}'] + ['{"tool":"press_key","params":{"key":"a"}}'] * 50)
ns['model'], ns['processor'] = object(), object()
ag = Agent(); prompts = []
ag._ask_model = lambda frame, text: (prompts.append(text), next(replies))[1]
t = 0.0; out = []
for i in range(12):
    out.append(valid(ag.step(obs('play', t, t=i), []))); t += 0.2
g = [a for a in out if a.tool != 'skip']
assert g[0].tool == 'sequence' and len(g[0].params['steps']) == 16 and g[0].params['steps'][0]['x'] == 319
assert g[2].tool == 'sequence' and len(g[2].params['steps']) == 2 * ns['CLICKS_MAX']
assert g[3].tool == 'move' and g[3].params == {'x': 0, 'y': H - 1}
assert any('It changed the screen' in p for p in prompts), prompts[1]
print('prompt sample:\n' + prompts[2])
# two refused macro programs switch the macro off
ag2 = Agent(); r2 = iter(['{"tool":"clicks","params":{"x":1,"y":1,"n":5}}'] * 10)
ag2._ask_model = lambda f, x: next(r2); t = 0.0
for i in range(8):
    a = ag2.step(obs('play', t, t=i, last_action={'ok': False, 'error': 'bad program'}), []); t += 0.2
assert ag2.macros is False and a.tool == 'click', a
print('macro auto-off after refusals ok')

# 5. failures never raise; Gemma disabled after 10
ag._ask_model = lambda f, x: (_ for _ in ()).throw(RuntimeError('CUDA OOM'))
for i in range(15):
    valid(ag.step(obs('play', t, t=i), [])); t += 0.2
assert ag.model is None
assert ag.step(types.SimpleNamespace(image=b'x', elapsed_s=1, info={}, last_action=None), []).tool == 'skip'

# 6. controls: click-to-start briefs get clicks first; "Press R to restart" gets R first
c = Controls('Click Play to start. Use WASD to fly, hold the left mouse button to fire.')
assert c.start_candidates(W, H)[0][0].startswith('click'), c.start_candidates(W, H)[0]
c = Controls("Press any key to begin; arrow keys move. When it ends press 'R' to restart!")
order = [l for l, _ in c.start_candidates(W, H)[:3]]
print('start order:', order)
assert order[0] == 'press r', order

# 7. speed of the code layer
ns['model'] = ns['processor'] = None
ag = Agent(); frames = [obs('play', i * 0.2, t=i) for i in range(200)]
t0 = time.time()
for o in frames:
    ag.step(o, [])
print(f'code layer {1000 * (time.time() - t0) / 200:.1f} ms/step')
print('ALL V2 TESTS PASSED')
