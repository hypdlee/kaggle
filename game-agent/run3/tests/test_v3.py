"""Mock-harness tests for the v3 agent (on top of v2), and the full v2 + v3 + router chain."""
import io, sys, time, types
from pathlib import Path
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'run1' / 'tests' / 'mock'))
G = {'__name__': '__main__'}
G['model'], G['processor'] = object(), object()           # pretend Gemma is loaded; _ask_* are replaced below
exec(compile((HERE / 'v2_agent_cell.py').read_text(), 'v2', 'exec'), G)
exec(compile((HERE / 'v3_agent_cell.py').read_text(), 'v3', 'exec'), G)
exec(compile((HERE / 'v3_agent_cell.py').read_text(), 'v3', 'exec'), G)   # re-run must rebuild on v2, not v3
Agent, Action = G['Agent'], G['Action']
assert Agent._is_v3 and not getattr(Agent._v2, '_is_v3', False)
W, H = 640, 480
VALID = {'click', 'move', 'press_key', 'sequence', 'skip'}


class World:
    """A tiny game: a player square that moves with the arrow keys, an enemy that drifts, a score counter."""
    def __init__(self, keys_work=True):
        self.px, self.ex, self.t, self.held, self.keys_work = 300, 50, 0, set(), keys_work

    def apply(self, a):
        if a.tool == 'sequence' and a.params.get('steps'):
            self.held = set(a.params['steps'][-1].get('keys') or [])

    def tick(self):
        self.t += 1
        self.ex = 50 + (self.t * 23) % 500
        if self.keys_work:
            self.px += 12 * (('ArrowRight' in self.held) - ('ArrowLeft' in self.held))
            self.px = max(20, min(600, self.px))

    def jpeg(self):
        img = Image.new('RGB', (W, H), (15, 15, 30))
        d = ImageDraw.Draw(img)
        d.rectangle([self.px, 380, self.px + 40, 420], fill=(60, 220, 60))
        d.rectangle([self.ex, 100, self.ex + 30, 130], fill=(220, 60, 60))
        b = io.BytesIO(); img.save(b, 'JPEG', quality=85); return b.getvalue()


def obs(world, elapsed, desc, controls, prev=None):
    cur = world.jpeg()
    return types.SimpleNamespace(image=cur, elapsed_s=elapsed, last_action=None,
                                 frames=[(elapsed - 0.2, prev or cur), (elapsed, cur)],
                                 info={'description': desc, 'controls': controls, 'width': W, 'height': H})


def valid(a):
    assert isinstance(a, Action) and a.tool in VALID, a
    p = a.params or {}
    for t in [p, *p.get('steps', [])]:
        if 'x' in t:
            assert 0 <= t['x'] < W and 0 <= t['y'] < H, a
    for s in p.get('steps', []):
        assert len(s.get('keys') or []) <= 8, a
    return a


def play(agent, desc, controls, seconds, gemma_reply, score_fn, keys_work=True):
    world, prev, t, acts = World(keys_work), None, 0.0, []
    agent.arm_log = []
    agent._ask_model = lambda frame, text: (agent.prompts.append(text), gemma_reply)[1]
    agent._ask_text = lambda frame, system, text, max_new_tokens=12: score_fn(t)
    for _ in range(int(seconds / 0.2)):
        o = obs(world, t, desc, controls, prev)
        prev = o.image
        a = valid(agent.step(o, []))
        acts.append(a)
        agent.arm_log.append(getattr(agent, 'arm', None))
        world.apply(a)
        world.tick()
        t += 0.2
    return acts


# --- genre guesses and number parsing ---
gg = G['guess_genre']
assert gg('Fly home destroying rival ships', 'hold the left mouse button to fire') == 'shooter'
assert gg('Race around the track', 'Arrow keys to steer, Up to accelerate') == 'racing'
assert gg('Earn cookies and buy upgrades', 'Click the cookie') == 'clicker'
assert gg('Solve the tile puzzle', 'Click tiles') == 'puzzle'
assert gg('Do the thing', 'Press keys') == 'other'
pn = G['parse_number']
assert pn('$1,250') == 1250 and pn('Score: 3.2k') == 3200 and pn('?') is None and pn('12 345') == 12345
print('genre + number parsing ok')

# --- 1. keyboard shooter: probe finds the live keys and the player, then score learning picks arms ---
ag = Agent(); ag.prompts = []
score = lambda t: str(int(t * 10))                        # score rises steadily
acts = play(ag, 'Shoot the enemies to score points.', 'Arrow keys move. Press Space to fire.', 130,
            '{"tool":"sequence","params":{"steps":[{"keys":["ArrowLeft"],"buttons":[],"x":500,"y":500,"duration_ms":0}]}}',
            score)
print('probe live keys:', ag.live_keys, '| avatar:', ag.avatar, '| genre:', ag.genre, '| arms:', ag.arms)
assert ag.live_keys == ['ArrowLeft', 'ArrowRight'], ag.live_keys
assert ag.avatar and 350 < ag.avatar[1] < 900, ag.avatar          # the player is in the lower part of the screen
assert ag.arms == ['gemma', 'sustain'], ag.arms
assert ag.persist_keys == ['Space'], ag.persist_keys
assert not any('barely changed' in q for q in ag.prompts[-20:]), 'moving enemy is not a still screen'
assert ag.score_readable and ag.best_score > 0
assert sum(ag.arm_windows.values()) >= 4 and all(ag.arm_windows[a] >= 1 for a in ag.arms), ag.arm_windows
sus = [a for a in acts if a.tool == 'sequence' and any('Space' in (s.get('keys') or []) for s in a.params['steps'])]
assert sus, 'sustain arm holds the fire key under Gemma moves'
p = ag.prompts[-1]
assert 'Keys that visibly do something in this game: ArrowLeft, ArrowRight.' in p and 'Score now:' in p, p
print('arm windows:', ag.arm_windows, '| rewards/s:', {k: [round(x, 1) for x in v] for k, v in ag.arm_rewards.items()})
print('last prompt:\n' + p)

# --- 2. score never readable: v3 stays on plain Gemma (= v2) ---
ag = Agent(); ag.prompts = []
play(ag, 'Shoot the enemies.', 'Arrow keys move. Press Space to fire.', 90,
     '{"tool":"press_key","params":{"key":"Space"}}', lambda t: '?')
assert not ag.score_readable and set(k for k, v in ag.arm_windows.items() if v) <= {'gemma'}, ag.arm_windows
assert ag.stats.get('arm_sustain', 0) == 0
print('unreadable score -> gemma only:', ag.arm_windows, '| score reads', ag.stats['score_read'])

# --- 3. bold hint after a flat best score ---
ag = Agent(); ag.prompts = []
play(ag, 'Collect coins for points.', 'Arrow keys move.', 75, '{"tool":"press_key","params":{"key":"ArrowUp"}}',
     lambda t: '50')
assert any('bolder' in q for q in ag.prompts), 'flat score must trigger the bold hint'
print('bold hint ok')

# --- 4. mouse shooter: reflex arm aims at the moving enemy and holds fire ---
ag = Agent(); ag.prompts = []
acts = play(ag, 'Destroy enemy ships to earn money.', 'WASD to fly, move the mouse to aim, hold the left mouse button to fire.',
            110, '{"tool":"sequence","params":{"steps":[{"keys":["a"],"buttons":[],"x":500,"y":500,"duration_ms":0}]}}',
            lambda t: str(int(t * 3)))
assert 'reflex' in ag.arms, ag.arms
refl = [a for a, arm in zip(acts, ag.arm_log) if arm == 'reflex' and a.tool == 'sequence'
        and a.params['steps'][0].get('buttons') == ['left'] and 'x' in a.params['steps'][0]]
ys = [a.params['steps'][0]['y'] for a in refl]
print('reflex actions:', len(refl), '| aimed y (enemy row is ~115):', sorted(set(ys))[:5])
assert refl and sum(80 <= y <= 150 for y in ys) / len(ys) > 0.5, 'reflex aims at the moving enemy'

# --- 5. clicker: bursts at the target Gemma chose ---
ag = Agent(); ag.prompts = []
acts = play(ag, 'Earn cookies, buy upgrades.', 'Click the big cookie. Click upgrades to buy them.', 110,
            '{"tool":"click","params":{"x":250,"y":400}}', lambda t: str(int(t * t)))
bursts = [a for a in acts if a.tool == 'sequence' and len(a.params['steps']) == 2 * G['CLICK_BURST']]
assert 'clicker' in ag.arms and bursts, (ag.arms, ag.arm_windows)
assert bursts[0].params['steps'][0]['x'] == 250 * (W - 1) // 999
print('clicker bursts:', len(bursts))

# --- 6. failures never raise ---
ag = Agent(); ag.prompts = []
ag._ask_text = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('CUDA OOM in score read'))
ag._ask_model = lambda f, x: '{"tool":"press_key","params":{"key":"Space"}}'
w, t = World(), 0.0
for i in range(60):
    valid(ag.step(obs(w, t, 'Score points.', 'Arrow keys.'), [])); t += 0.2
assert ag.step(types.SimpleNamespace(image=b'bad', elapsed_s=t, info={}, last_action=None), []).tool == 'skip'
print('failures handled')

# --- 7. V3_ENABLE=False is exactly v2 ---
G['V3_ENABLE'] = False
ag = Agent(); ag.prompts = []
play(ag, 'Shoot the enemies.', 'Arrow keys move. Press Space to fire.', 30, '{"tool":"press_key","params":{"key":"Space"}}',
     lambda t: '5')
assert ag.stats.get('probe', 0) == 0 and ag.stats.get('score_read', 0) == 0
G['V3_ENABLE'] = True
print('V3_ENABLE=False behaves as v2')

# --- 8. per-step cost of the code layer (Gemma mocked) ---
ag = Agent(); ag.prompts = []
t0 = time.time()
acts = play(ag, 'Destroy enemy ships.', 'WASD to fly, hold the left mouse button to fire.', 40,
            '{"tool":"skip","params":{}}', lambda t: str(int(t)))
print(f'code layer: {1000 * (time.time() - t0) / len(acts):.1f} ms per step')
print('ALL V3 TESTS PASSED')
