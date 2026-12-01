# ===================== 12g. Analyst + controller (after Duck / Daniel Franzen's ARC-AGI-3 harness) =====================
# The 0.360 agent asks the model for every input; a reply takes 0.25-0.4 s while the game moves every 0.2 s, and
# measured on a sample game a perfect player drops from 0.825 to 0.259 with a 0.4 s delay. Here the model works in
# the background as an analyst and the inputs come from code it writes:
#   - The analyst is one running conversation per game with Qwen's reasoning on (earlier turns stay in the prompt and
#     in the server's prefix cache). Each round it sees the game area now and a few seconds ago, what the code
#     perception finds, the score readings and how its controller is doing.
#   - It can test ideas in Python on the recent frames (a `run` block; the output comes back as the next turn, up to
#     ANALYST_TOOL_STEPS per round) before it writes `def policy(s)`.
#   - policy(s) runs on the CPU at every decision point (0.2 s) with no model in the loop. It returns a command line,
#     "" (no input) or None (the fast model actor decides this tick, e.g. on menus).
#   - The analyst also writes the notes the actor reads (it replaces the background coach) and an ACT line the
#     actor's slot plays when no controller is installed yet.
# Everything degrades to the 0.360 agent: no controller, a controller that errors or is too slow, or the analyst
# failing, all hand the tick to the original actor.
import ast, builtins, math, threading, traceback
import json as _json
import urllib.request as _urlreq
from collections import deque

try:
    import scipy.ndimage as _ndi
except Exception:
    _ndi = None

ANALYST = globals().get('ANALYST', True)
ANALYST_THINK = globals().get('ANALYST_THINK', False)   # run17: reasoning off, more rounds
ANALYST_TOOL_STEPS = int(globals().get('ANALYST_TOOL_STEPS', 2))   # python test runs per round
ANALYST_GAP_S = 2.0            # pause between rounds
ANALYST_TOKENS = 2400          # reasoning + reply budget per call with thinking on
ANALYST_PLAIN_TOKENS = 1400    # reply budget without thinking (and for the fallback)
ANALYST_TIMEOUT_S = 75
HIST_MAX_CHARS = 60000         # about 18k tokens of conversation (server context 32k)
HIST_KEEP_CHARS = 32000        # cut back to this in one step, so the cached prefix survives many rounds
TOOL_OUT_CHARS = 2500
POLICY_CALL_BUDGET_S = 0.05    # one controller call; 3 overruns switch it off
POLICY_STATIC_DEFER = 10       # this many unchanged ticks in a row (2 s): let the actor try something
PSW, PSH = 160, 100            # perception resolution (the controller's s.frame)
FRAME_KEEP = 24                # small frames kept for the analyst's python (about 5 s at 0.2 s)

POLICY_API = '''policy(s) is called at every decision point (5 times a second) and must return within a few ms.
It returns ONE of:
  a command line, e.g. "click 500 300", "tap Space", "hold ArrowLeft", "hold ArrowRight 150; tap Space",
      "move 400 620", "hold Mouse 500 500 300", "clicks 480 520 3", "drag 100 500 900 500"
      (the player's commands: click X Y, clicks X Y N, move X Y, drag X1 Y1 X2 Y2, tap KEY [N], hold KEYS [MS],
       hold KEYS+Mouse X Y [MS], wait MS; a hold without MS lasts until the next call, 0.2 s later)
  ""    no input this tick (running holds are released)
  None  let the fast model actor decide this tick (menus, game-over screens, anything your code does not handle)
Coordinates are on the same 0-999 grid as the screenshots (x right, y down) over the game area.
s (read only, except s.mem):
  s.t        seconds since the game started        s.score   last score reading (number) or None
  s.objs     objects: connected areas of one colour, background excluded, biggest first (up to 48)
  s.moving   the objects in s.objs that moved since the last call (tracked), with velocity
  s.changed  fraction of the screen that changed since the last call (0..1); s.static = calls in a row unchanged
  s.frame    the game area as a numpy uint8 array (100, 160, 3), row = y, column = x (multiply by 6.25 / 10 for 0-999)
  s.last     your command from the last call       s.mem   a dict kept between calls (timers, phases, state)
Each object o: o.x, o.y (centre, 0-999), o.w, o.h (size, 0-999), o.area (fraction of the screen), o.r, o.g, o.b
  (median colour), o.vx, o.vy (grid units per second, 0 if not tracked).
Helpers: dist(a, b), closest(objs, x, y), near(objs, x, y, radius), color(objs, r, g, b, tol=60), biggest(objs),
  inside(o, x1, y1, x2, y2), clamp(v, lo, hi); math and np (numpy). No imports, no while loops, no files.'''

TOOL_API = '''Test code (```python run```) runs once on the recent frames and you get what it prints. Available:
  F      list of (t, frame) for the last few seconds, oldest first; frame is a numpy uint8 array (100, 160, 3)
  S      list of the controller states s for those frames (same fields as policy's s, s.mem = {})
  objects(frame)        the objects the perception finds in a frame
  diff(a, b)            fraction of pixels that differ between two frames, and their bounding box in 0-999 units
  run_policy(code, s)   define a policy from source code and call it on a state: returns its command or the error
  print(...), np, math and the helpers above. Keep it short; the output is cut at 2500 characters.'''

SYSTEM_ANALYST = f'''You are an expert video-game player and programmer. A browser game you have never seen runs in real time for 10 minutes; its score is the best progress reached (dying costs nothing but time, so experiment early). A fast model presses buttons for you, but it reacts 0.3-0.4 s late, which loses most real-time games. You win by writing a Python controller, policy(s), that runs at every 0.2 s decision point with no delay, and by improving it as you learn the game.

Every round you get: the brief and controls, screenshots of the game area (oldest first, the last is NOW; a green-tinted one marks what moved in the last 0.5 s), what the code perception sees, the score readings, how your controller is doing, and the recent inputs.

{POLICY_API}

{TOOL_API}

How to work:
- First find out what you control and how it responds: which keys move what, by how much per tick, what kills you, what scores. Measure it from the frames with test code rather than guessing.
- Write closed-loop controllers that react to positions and velocities each tick (steer toward the gap, fire at the nearest enemy, jump when the obstacle is this close, release when the bar is long enough). Fixed rhythms that ignore the screen lose.
- Return None for menus, title and game-over screens: the actor clicks through them.
- When the score stalls or the game keeps ending, find the cause and change the logic, not only the numbers. Keep what works.
- This is one conversation for the whole game; build on what you found in earlier rounds.

Reply format (after your reasoning), each on one line:
SCREEN: what is on screen now
SCORE: the score, money, distance or level shown now (number only), or ?
LEARNED: what you know so far about controls, rules, dangers and scoring
PLAN: what the controller should do next
ACT: one command line for the actor to play now (used when no controller is running)
Then at most ONE code block:
  ```python run
  (test code; you will see its output and can then write the controller)
  ```
or
  ```python policy
  def policy(s):
      ...
  ```
or no block to keep the current controller. Write a policy block as soon as you have a reasonable first idea; improve it in later rounds.'''


# ---- objects and perception (from cell 12c) -----------------------------------------------------------------------
class _O:
    __slots__ = ('x', 'y', 'w', 'h', 'area', 'r', 'g', 'b', 'vx', 'vy', 'id')

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k, 0))

    def __repr__(self):
        v = f' v=({self.vx:.0f},{self.vy:.0f})' if (self.vx or self.vy) else ''
        return (f'obj(x={self.x},y={self.y},w={self.w},h={self.h},area={self.area:.3f},'
                f'rgb=({self.r},{self.g},{self.b}){v})')


class _S:
    pass


def _p_dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _p_closest(objs, x, y):
    return min(objs, key=lambda o: (o.x - x) ** 2 + (o.y - y) ** 2) if objs else None


def _p_near(objs, x, y, radius):
    return [o for o in objs if (o.x - x) ** 2 + (o.y - y) ** 2 <= radius * radius]


def _p_color(objs, r, g, b, tol=60):
    return [o for o in objs if abs(o.r - r) + abs(o.g - g) + abs(o.b - b) <= tol]


def _p_biggest(objs):
    return max(objs, key=lambda o: o.area) if objs else None


def _p_inside(o, x1, y1, x2, y2):
    return o is not None and x1 <= o.x <= x2 and y1 <= o.y <= y2


def _p_range(*a):
    r = range(*a)
    if len(r) > 5000:
        raise ValueError('range too long')
    return r


_SAFE_NAMES = ['abs', 'min', 'max', 'len', 'sorted', 'sum', 'round', 'int', 'float', 'bool', 'str', 'list', 'dict',
               'tuple', 'set', 'enumerate', 'zip', 'any', 'all', 'isinstance', 'reversed', 'map', 'filter', 'divmod',
               'pow', 'repr', 'None', 'True', 'False', 'Exception', 'ValueError', 'KeyError', 'IndexError',
               'ZeroDivisionError', 'TypeError']
_SAFE_BUILTINS = {n: getattr(builtins, n) for n in _SAFE_NAMES if hasattr(builtins, n)}
_SAFE_BUILTINS['range'] = _p_range
_BANNED_NAMES = {'eval', 'exec', 'open', 'compile', '__import__', 'getattr', 'setattr', 'delattr', 'globals',
                 'locals', 'vars', 'input', 'breakpoint', 'exit', 'quit', 'help', 'memoryview', 'type', 'object'}


def _validate(tree, need_policy):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.With,
                             ast.AsyncFunctionDef, ast.AsyncWith, ast.AsyncFor, ast.Await, ast.ClassDef)):
            return f'{type(node).__name__} is not allowed'
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            return f'attribute {node.attr} is not allowed'
        if isinstance(node, ast.Name) and (node.id in _BANNED_NAMES or node.id.startswith('__')):
            return f'name {node.id} is not allowed'
    if need_policy and not any(isinstance(n, ast.FunctionDef) and n.name == 'policy' for n in tree.body):
        return 'no function named policy'
    return None


def _base_ns():
    return {'__builtins__': dict(_SAFE_BUILTINS), 'np': np, 'math': math, 'dist': _p_dist, 'closest': _p_closest,
            'near': _p_near, 'color': _p_color, 'biggest': _p_biggest, 'inside': _p_inside, 'clamp': _clamp}


def _objects_of(a):
    """Objects in a small frame (PSH, PSW, 3) uint8/int16: one connected area per colour, biggest first."""
    a = a.astype(np.int16)
    q = a // 32
    key = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    counts = np.bincount(key.ravel(), minlength=512)
    bgk = int(counts.argmax())
    objs = []
    if _ndi is None:
        return objs, bgk
    order = [int(c) for c in np.argsort(counts)[::-1][:24] if c != bgk and counts[c] >= 3][:16]
    for c in order:
        lab, n = _ndi.label(key == c)
        if not n:
            continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        slices = _ndi.find_objects(lab)
        for idx in np.argsort(sizes)[::-1][:6]:
            if sizes[idx] < 2:
                break
            sl = slices[idx - 1]
            m = lab[sl] == idx
            ys, xs = np.nonzero(m)
            col = np.median(a[sl][m], axis=0)
            objs.append(_O(x=int((xs.mean() + sl[1].start + 0.5) * 1000 / PSW),
                           y=int((ys.mean() + sl[0].start + 0.5) * 1000 / PSH),
                           w=int((sl[1].stop - sl[1].start) * 1000 / PSW),
                           h=int((sl[0].stop - sl[0].start) * 1000 / PSH),
                           area=float(sizes[idx]) / (PSW * PSH),
                           r=int(col[0]), g=int(col[1]), b=int(col[2]), id=len(objs)))
    objs.sort(key=lambda o: -o.area)
    return objs[:48], bgk


class _Perception:
    def __init__(self):
        self.prev = None
        self.prev_t = None
        self.prev_objs = []
        self.static = 0

    def update(self, small, t):
        a = small.astype(np.int16)
        objs, _ = _objects_of(a)
        moving, changed = [], 1.0
        if self.prev is not None:
            changed = float((np.abs(a - self.prev).sum(2) > 60).mean())
            dt = max(1e-3, t - self.prev_t) if self.prev_t is not None else 0.2
            pairs = []
            for i, o in enumerate(objs):
                for j, pv in enumerate(self.prev_objs):
                    if abs(o.r - pv.r) + abs(o.g - pv.g) + abs(o.b - pv.b) > 60:
                        continue
                    if not (0.5 <= (o.area + 1e-6) / (pv.area + 1e-6) <= 2.0):
                        continue
                    d = math.hypot(o.x - pv.x, o.y - pv.y)
                    if d < 220.0:
                        pairs.append((d, i, j))
            pairs.sort()
            di, dj = set(), set()
            for d, i, j in pairs:
                if i in di or j in dj:
                    continue
                di.add(i)
                dj.add(j)
                o, pv = objs[i], self.prev_objs[j]
                o.vx, o.vy = (o.x - pv.x) / dt, (o.y - pv.y) / dt
                if math.hypot(o.vx, o.vy) > 25:
                    moving.append(o)
        self.static = self.static + 1 if changed < 0.002 else 0
        self.prev, self.prev_t, self.prev_objs = a, t, objs
        return objs, moving, changed


def _diff(a, b):
    m = np.abs(a.astype(np.int16) - b.astype(np.int16)).sum(2) > 60
    if not m.any():
        return 0.0, None
    ys, xs = np.nonzero(m)
    return float(m.mean()), (int(xs.min() * 1000 / PSW), int(ys.min() * 1000 / PSH),
                             int((xs.max() + 1) * 1000 / PSW), int((ys.max() + 1) * 1000 / PSH))


def _parse_num(sc):
    m = re.search(r'-?\d[\d,]*\.?\d*', sc or '')
    if not m:
        return None
    try:
        return float(m.group(0).replace(',', ''))
    except ValueError:
        return None


class _Controller:
    def __init__(self, code, fn, el, score):
        self.code, self.fn = code, fn
        self.installed, self.score0 = el, score
        self.calls = self.inputs = self.defers = self.errors = self.overruns = self.err_streak = 0
        self.last_error = ''
        self.disabled = ''


def _exec_tool(code, frames, states, objects_fn):
    out = []

    def _print(*a, **k):
        out.append(' '.join(str(x) for x in a))
        if sum(len(x) for x in out) > TOOL_OUT_CHARS * 2:
            raise ValueError('too much output')

    def run_policy(src, s):
        try:
            tr = ast.parse(src)
            bad = _validate(tr, True)
            if bad:
                return 'rejected: ' + bad
            ns = _base_ns()
            exec(compile(tr, '<test-policy>', 'exec'), ns)
            return ns['policy'](s)
        except Exception as e:
            return f'error: {type(e).__name__}: {e}'

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f'SyntaxError: {e}'
    bad = _validate(tree, False)
    if bad:
        return 'rejected: ' + bad
    ns = _base_ns()
    ns['__builtins__']['print'] = _print
    ns.update(F=frames, S=states, objects=objects_fn, diff=_diff, run_policy=run_policy)
    t0 = time.time()
    try:
        exec(compile(tree, '<test>', 'exec'), ns)
    except Exception as e:
        out.append(f'{type(e).__name__}: {e}  ({traceback.format_exc(limit=-1).splitlines()[-2].strip()[:100]})')
    txt = '\n'.join(out) or '(no output)'
    if len(txt) > TOOL_OUT_CHARS:
        txt = txt[:TOOL_OUT_CHARS // 2] + '\n...\n' + txt[-TOOL_OUT_CHARS // 2:]
    return txt + f'\n[ran in {time.time() - t0:.2f} s]'


def _an_trace(rec):
    tr = globals().get('_trace')          # the offline eval's per-step trace; absent in the submission
    if tr is not None:
        try:
            tr(dict(rec, k='model'))
        except Exception:
            pass


class _AnalystClient(FlashNextBackend):
    """Chat completion over the game's conversation; reasoning kept in the history."""

    def chat(self, msgs, think):
        body = {'model': self.model, 'messages': msgs, 'skip_special_tokens': True,
                'max_tokens': ANALYST_TOKENS if think else ANALYST_PLAIN_TOKENS,
                'chat_template_kwargs': {'enable_thinking': bool(think)}}
        if think:
            body.update(temperature=0.6, top_p=0.95, top_k=20)
        else:
            body.update(temperature=0.0, top_p=1.0, top_k=1)
        req = _urlreq.Request(f'{self.url}/v1/chat/completions', data=_json.dumps(body).encode(),
                              headers={'Content-Type': 'application/json'})
        with _urlreq.urlopen(req, timeout=ANALYST_TIMEOUT_S) as r:
            msg = _json.loads(r.read())['choices'][0]['message']
        a = (msg.get('content') or '').strip()
        rs = (msg.get('reasoning_content') or '').strip()
        mm = re.search(r'(?s)<think>(.*?)</think>', a)
        if mm:
            rs, a = rs or mm.group(1).strip(), a.replace(mm.group(0), '').strip()
        if '<think>' in a and '</think>' not in a:
            rs, a = rs or a.replace('<think>', '').strip(), ''
        return a, rs


ANALYST_CLIENT = _AnalystClient(FLASH_URL, SERVED_MODEL_NAME)


def _block(text, kind):
    m = re.search(r'```python[ \t]+' + kind + r'[^\n]*\n(.*?)```', text, re.S)
    if m:
        return m.group(1)
    if kind == 'policy':
        m = re.search(r'```(?:python)?[^\n]*\n(\s*def policy\(.*?)```', text, re.S)
        if m:
            return m.group(1)
    return None


class AnalystAgent(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.an_hist = []              # (user_text, assistant_text) turns
        self.an_future = None
        self.an_next = 0.0
        self.an_rounds = 0
        self.an_frames = deque(maxlen=FRAME_KEEP)   # (el, small frame)
        self.an_states = deque(maxlen=FRAME_KEEP)
        self.an_act = None             # ACT line from the analyst, played once by the actor slot
        self.an_lock = threading.Lock()
        self.ctl = None
        self.ctl_hist = []
        self.ctl_err = ''
        self.pmem = {}
        self.pol_last = ''
        self.percep = _Perception()
        self.num_scores = deque(maxlen=12)
        self.cur_state = None
        if not hasattr(self, 'an_pool'):
            self.an_pool = ThreadPoolExecutor(max_workers=1)

    # ---- the analyst (background thread) -----------------------------------------------------------------
    def _state_text(self):
        s = self.cur_state
        if s is None:
            return 'no perception yet'
        lines = [f'screen changed {100 * s.changed:.1f}% since the last tick; static ticks {s.static}']
        if s.moving:
            lines.append('moving: ' + '; '.join(repr(o) for o in s.moving[:8]))
        small = [o for o in s.objs if o.area < 0.01][:12]
        big = [o for o in s.objs if o.area >= 0.01][:8]
        lines.append('small objects: ' + ('; '.join(repr(o) for o in small) or 'none'))
        lines.append('large areas: ' + ('; '.join(repr(o) for o in big) or 'none'))
        return '\n'.join(lines)

    def _ctl_text(self, el):
        c = self.ctl
        if c is None:
            return ('No controller is running yet: the slow actor is playing.'
                    + (f' Your last controller was rejected: {self.ctl_err}' if self.ctl_err else ''))
        t = (f'Your controller (installed {el - c.installed:.0f} s ago): {c.calls} calls, {c.inputs} inputs, '
             f'{c.defers} handed to the actor, {c.errors} errors, {c.overruns} too slow')
        if c.disabled:
            t += f'. SWITCHED OFF: {c.disabled}'
        if c.last_error:
            t += f'. Last error: {c.last_error}'
        if c.score0 is not None and self.num_scores:
            t += f'. Score when installed {c.score0:g}, now {self.num_scores[-1][1]:g}'
        if self.ctl_err:
            t += f'. Your last new controller was rejected: {self.ctl_err}'
        return t + '\n```python\n' + c.code[:3000] + '\n```'

    def _round_request(self, info, el):
        imgs = self._plan_images(el)
        pics = [im for _, im in imgs]
        names = [f'{el - t:.0f} s ago' for t, _ in imgs[:-1]]
        diff = self._an_diff_image()
        if diff is not None:
            pics = pics[:-1] + [diff] + pics[-1:]
            names.append('NOW with what moved in the last 0.5 s tinted green')
        names.append('NOW')
        text = [self._brief(info), self._time(info, el)]
        if self.scores:
            text.append('Score readings: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in list(self.scores)[-8:]))
        text.append('What the code perception sees now:\n' + self._state_text())
        text.append(self._ctl_text(el))
        if self.ctl_hist:
            text.append('Earlier controllers this game: ' + ' | '.join(self.ctl_hist[-4:]))
        text.append('Recent inputs (oldest first):\n' + self._log_text(6) + '\n' + 'Controller inputs: ' + self.pol_last)
        text.append('Images: ' + '; '.join(f'({i + 1}) {n}' for i, n in enumerate(names)) + '.')
        text.append(f'Round {self.an_rounds + 1}. Reply in the format.')
        return pics, '\n'.join(text)

    def _an_diff_image(self):
        """The game area NOW with the pixels that changed in the last ~0.5 s tinted green."""
        try:
            fr = list(self.frames)
            if len(fr) < 2:
                return None
            now_t, now_j = fr[-1]
            older = [f for f in fr[:-1] if f[0] <= now_t - 0.5]
            _, then_j = older[-1] if older else fr[-2]
            a = np.asarray(Image.open(io.BytesIO(then_j)).convert('RGB'), dtype=np.int16)
            b = np.asarray(Image.open(io.BytesIO(now_j)).convert('RGB'), dtype=np.int16)
            if a.shape != b.shape:
                return None
            m = np.abs(b - a).max(2) > 40
            if m.mean() < 0.0005:
                return None
            o = b.copy()
            o[m] = (0.35 * b[m] + 0.65 * np.array([0, 255, 0])).astype(np.int16)
            return self._view(Image.fromarray(o.clip(0, 255).astype(np.uint8)))
        except Exception:
            return None

    def _hist_msgs(self):
        msgs = [{'role': 'system', 'content': SYSTEM_ANALYST}]
        for u, a in self.an_hist:
            msgs.append({'role': 'user', 'content': u})
            msgs.append({'role': 'assistant', 'content': a})
        return msgs

    def _hist_add(self, user, reasoning, answer):
        kept = (f'<think>\n{reasoning[:4000]}\n</think>\n\n' if reasoning else '') + answer
        self.an_hist.append((user, kept))
        if sum(len(u) + len(a) for u, a in self.an_hist) > HIST_MAX_CHARS:
            while self.an_hist and sum(len(u) + len(a) for u, a in self.an_hist) > HIST_KEEP_CHARS:
                self.an_hist.pop(0)

    def _call(self, msgs):
        t0 = time.time()
        a, rs = ANALYST_CLIENT.chat(msgs, ANALYST_THINK)
        fb = False
        if ANALYST_THINK and not re.search(r'(PLAN|ACT)\s*:', a):
            fb = True
            a, _ = ANALYST_CLIENT.chat(msgs, False)
        _an_trace({'mode': 'analyst' + ('-fallback' if fb else ''), 's': round(time.time() - t0, 2),
                   'out': a[:300], 'think': len(rs)})
        return a, rs

    def _round(self, pics, text, frames, states, epoch_log):
        """One analyst round: a reply, optional test runs, then the final reply. Returns the final reply text."""
        content = [{'type': 'image_url', 'image_url': {'url': ANALYST_CLIENT._data_url(im)}} for im in pics]
        content.append({'type': 'text', 'text': text})
        msgs = self._hist_msgs() + [{'role': 'user', 'content': content}]
        a, rs = self._call(msgs)
        if epoch_log is not self.log:            # a new game started meanwhile
            return None
        self._hist_add(text + '\n[screenshots omitted from the history]', rs, a)
        for step in range(ANALYST_TOOL_STEPS):
            code = _block(a, 'run')
            if not code or _block(a, 'policy'):
                break
            out = _exec_tool(code, list(frames), list(states), lambda f: _objects_of(f)[0])
            follow = (f'Output of your test code:\n{out}\n'
                      + ('Now reply in the format; you may run one more test or write the controller.'
                         if step + 1 < ANALYST_TOOL_STEPS else
                         'No more test runs this round: reply in the format and write the controller (policy block).'))
            msgs = self._hist_msgs() + [{'role': 'user', 'content': follow}]
            a, rs = self._call(msgs)
            if epoch_log is not self.log:
                return None
            self._hist_add(follow, rs, a)
        return a

    def _apply(self, out, el):
        fields = {}
        for line in out.splitlines():
            m = re.match(r'\s*(SCREEN|SCORE|LEARNED|PLAN|ACT)\s*:\s*(.*)', line)
            if m:
                fields[m.group(1)] = m.group(2).strip()
        notes = [f'{k}: {fields[k][:240]}' for k in ('SCREEN', 'LEARNED', 'PLAN') if fields.get(k)]
        if notes:
            self.notes = '\n'.join(notes)
        sc = fields.get('SCORE', '').strip()
        if sc and sc != '?' and re.search(r'\d', sc) and len(sc) <= 24:
            self.scores.append((el, sc[:24]))
            v = _parse_num(sc)
            if v is not None:
                self.num_scores.append((el, v))
        if fields.get('ACT') and self.ctl is None:
            ops = parse_program(fields['ACT'])
            if ops:
                self.an_act = ops
        code = _block(out, 'policy')
        if code:
            self._install(code, el)

    def _install(self, code, el):
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            self.ctl_err = f'syntax error: {e}'
            return
        bad = _validate(tree, True)
        if bad:
            self.ctl_err = bad
            return
        ns = _base_ns()
        try:
            exec(compile(tree, '<policy>', 'exec'), ns)
            fn = ns['policy']
            if self.cur_state is not None:
                st = _S()
                st.__dict__.update(self.cur_state.__dict__)
                st.mem = {}
                res = fn(st)
                if res is not None and not isinstance(res, str):
                    raise TypeError(f'policy returned {type(res).__name__}, not a str or None')
        except Exception as e:
            self.ctl_err = f'{type(e).__name__}: {e}'[:300]
            return
        c = self.ctl
        if c is not None:
            self.ctl_hist.append(f'{el - c.installed:.0f}s: {c.calls} calls, {c.errors} errors'
                                 + (f', score {c.score0:g}->{self.num_scores[-1][1]:g}'
                                    if c.score0 is not None and self.num_scores else ''))
        self.pmem = {}
        self.ctl = _Controller(code, fn, el, self.num_scores[-1][1] if self.num_scores else None)
        self.ctl_err = ''

    def _analyst_tick(self, info, el):
        f = self.an_future
        if f is not None and f.done():
            self.an_future = None
            try:
                out = f.result()
            except Exception as e:
                print('analyst error:', repr(e)[:200])
                _an_trace({'mode': 'analyst-error', 'out': repr(e)[:200]})
                out = None
            if out:
                self._apply(out, el)
            self.an_rounds += 1
            self.an_next = el + ANALYST_GAP_S
        if self.an_future is None and el >= self.an_next and MANAGER.ready() and self.frames:
            pics, text = self._round_request(info, el)
            frames, states, log = list(self.an_frames), list(self.an_states), self.log
            self.an_future = self.an_pool.submit(self._round, pics, text, frames, states, log)

    # ---- the fast loop -----------------------------------------------------------------------------------
    def _step(self, obs, tools):
        if not ANALYST:
            return super()._step(obs, tools)
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        info = getattr(obs, 'info', None) or {}
        desc = str(info.get('description', ''))
        if el < self.last_elapsed - 0.5 or (self.desc is not None and desc != self.desc) or not hasattr(self, 'an_hist'):
            self._new_game()
        self.desc = desc
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])
        self._update_crop(frame, W, H)
        area = frame.crop(self.fbox) if self.fbox else frame
        small = np.asarray(area.resize((PSW, PSH), Image.BILINEAR), dtype=np.uint8)
        objs, moving, changed = self.percep.update(small, el)
        s = _S()
        s.t, s.objs, s.moving, s.changed, s.static = el, objs, moving, changed, self.percep.static
        s.score = self.num_scores[-1][1] if self.num_scores else None
        s.last, s.frame, s.mem = self.pol_last, small, self.pmem
        self.cur_state = s
        st = _S()
        st.__dict__.update(s.__dict__)
        st.mem = {}
        self.an_frames.append((round(el, 2), small))
        self.an_states.append(st)
        self._analyst_tick(info, el)

        c = self.ctl
        res = None
        if c is not None and not c.disabled and s.static < POLICY_STATIC_DEFER:
            t0 = time.time()
            try:
                res = c.fn(s)
                c.err_streak = 0
                if res is not None and not isinstance(res, str):
                    raise TypeError(f'returned {type(res).__name__}')
            except Exception as e:
                c.errors += 1
                c.err_streak += 1
                c.last_error = f'{type(e).__name__}: {e}'[:200]
                if c.err_streak >= 3:
                    c.disabled = '3 errors in a row'
                res = None
            dt = time.time() - t0
            if dt > POLICY_CALL_BUDGET_S:
                c.overruns += 1
                if c.overruns >= 3:
                    c.disabled = f'too slow ({1000 * dt:.0f} ms per call)'
            c.calls += 1
            if res is None:
                c.defers += 1
        if res is None:
            if c is None and self.an_act and self.mode != 'analyst-act' and MANAGER.ready():
                ops, self.an_act = self.an_act, None      # the analyst's ACT line, once, before the next actor guess
                self.last_elapsed = el
                self.mode = 'analyst-act'
                self.frames.append((el, obs.image))
                self.prev_small = _small(frame)
                if id(tools) != self._tools_id:
                    self.table, self._tools_id = ToolTable(tools), id(tools)
                return self._send(ops, W, H, el, None), T('ACT_SECONDS')
            return super()._step(obs, tools)
        # the controller plays this tick
        self.last_elapsed = el
        self.frames.append((el, obs.image))
        self.prev_small = _small(frame)
        self.run_entry = self.next_entry = None
        self.commit_until = -1.0
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)
        ops = parse_program(res) if res.strip() else []
        if ops:
            comp = Compiler(W, H, self.table, self.pointer, self.box)
            action = comp.compile(ops, self.use_sequence)
            self.pointer = (comp.px, comp.py)
            c.inputs += 1
        else:
            action = Action(tool='wait', params={'duration_ms': 50}) if self.table.has('wait') else Action('skip')
        self.pol_last = fmt_program(ops) or 'none'
        self.mode = 'policy'
        self.last_tool, self.last_action = action.tool, f'[policy] {self.pol_last}'
        self.steps += 1
        return action, 0.0


if ANALYST:
    BACKGROUND_COACH.available = lambda: False      # the analyst writes the notes; the coach's server slot is free
    QwenAgent = AnalystAgent                        # cell 18 builds MODEL_AGENT from this name
print('analyst + controller', 'on' if ANALYST else 'off', '| thinking', 'on' if ANALYST_THINK else 'off')
