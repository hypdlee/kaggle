# ===================== 12c. Code-policy agent (added on top of GGA Agent 0.339+) =====================
# The model no longer has to react in real time. It writes a small Python controller, policy(s), that runs on the CPU
# every step (about 5 times a second) from what is on screen now (objects, what moves and how fast), and it rewrites
# that controller in the background from what happened (score, errors, how the game went). Idea adapted from Tufa
# Labs' ARC-AGI-3 "Duck" harness (the model plays by writing and running code). Menus, unchanged screens and anything
# the policy declines (returns None) go to the original agent, so nothing it already handles is lost.
import ast
import builtins
import math
import traceback
from concurrent.futures import ThreadPoolExecutor

try:
    from scipy import ndimage as _ndi
except Exception:                       # scipy is in the Kaggle image; without it perception gets no objects
    _ndi = None

POLICY_ENABLE = globals().get('POLICY_ENABLE', True)
POLICY_EVERY_S = 12.0          # rewrite the policy at least this often while playing
POLICY_MIN_GAP_S = 4.0         # never ask for a rewrite more often than this
POLICY_MAX_TOKENS = 1100
POLICY_CALL_BUDGET_S = 0.05    # one policy call must finish within this; 3 overruns disable it
POLICY_STATIC_DEFER = 5        # this many unchanged steps in a row (about 1 s): let the original agent act
POLICY_PAD = 0.0               # seconds to pad a policy step (0 = act every harness tick)
PSW, PSH = 160, 100            # perception resolution
ARB_ENABLE = globals().get('ARB_ENABLE', True)   # switch between plain agent and policy by measured score gain
ARB_PHASE_S = 15.0             # length of one trial phase
ARB_TRIALS = 4                 # trial phases at the start of a game (plain, policy, plain, policy)
ARB_RECHECK_S = 120.0          # after the trials, give the other controller one phase this often
ARB_MODE = globals().get('ARB_MODE', 'stall')   # 'stall': policy only when the plain agent is stuck; 'trial': eval9
STALL_S = float(globals().get('STALL_S', 30.0))        # no score rise for this long (plain playing) -> try the policy
STALL_WARMUP_S = 20.0          # the plain agent always starts the game
POLICY_TRY_S = float(globals().get('POLICY_TRY_S', 25.0))  # the policy keeps control while it raised the score this recently
PLAIN_MIN_S = 30.0             # after a failed policy try the plain agent plays at least this long (doubles per failure)
SCORE_EVERY_S = 4.0            # dedicated score reading this often (cheap model call, number only)
SYSTEM_SCORE = ('You read the score of a video game from a screenshot. Reply with only the number the game shows as '
                'the player\'s score, points, money, distance or level (digits only, no words), or ? if there is none.')

POLICY_API = '''Your policy is called about 5 times a second (every 0.2 s) and must return quickly.
policy(s) returns ONE of:
  a command line string, e.g. "click 500 300", "tap Space", "hold ArrowLeft", "hold ArrowRight 150; tap Space",
      "move 400 620", "hold Mouse 500 500 300", "clicks 480 520 3", "drag 100 500 900 500"
      (same commands as the player: click X Y, clicks X Y N, move X Y, drag X1 Y1 X2 Y2, tap KEY [N],
       hold KEYS [MS], hold KEYS+Mouse X Y [MS], wait MS; a hold without MS lasts until the next call)
  ""   to send no input this tick
  None to let the slower model decide this tick (use it for menus or situations your code does not handle)
All coordinates are on a 0-999 grid over the game screen (x to the right, y down), like the grid on the screenshot.

s (read only, except s.mem):
  s.t        seconds since this game started
  s.objs     objects on screen: connected areas of one colour (background excluded), biggest first (up to 48);
             a small dot on a line or a coin on a platform is its own object
  s.moving   the objects in s.objs that are moving (tracked between calls), with velocity
  s.changed  fraction of the screen that changed since the last call (0..1)
  s.static   number of calls in a row with almost no change
  s.score    last score read from the screen (number) or None
  s.last     the command your policy sent last call
  s.frame    the screen as a numpy uint8 array of shape (100, 160, 3) (row = y, column = x)
  s.mem      a dict you can read and write; it persists between calls (use it for timers and state machines)
Each object o has: o.x, o.y (centre, 0-999), o.w, o.h (size, 0-999 units), o.area (fraction of the screen),
  o.r, o.g, o.b (mean colour 0-255), o.vx, o.vy (velocity in grid units per second, 0 if not moving)
Helpers: dist(a, b), closest(objs, x, y), near(objs, x, y, radius), color(objs, r, g, b, tol=60),
  biggest(objs), inside(o, x1, y1, x2, y2), clamp(v, lo, hi). math and np (numpy) are available.
Rules: no imports, no while loops, no files; keep loops small; deterministic code; return a str, "" or None.'''

SYSTEM_POLICY = f'''You are an expert game programmer. A browser game you have never seen is running in real time. You play it by writing a Python controller that reacts to what is on screen every 0.2 seconds, much faster than you could press buttons yourself. You get the brief, the controls, the screenshot NOW, the list of objects the code sees, the score history, and your current controller with how it is doing.

{POLICY_API}

How to write a good controller:
- Work out which object you control and what you must react to (enemies, gaps, targets, lanes, timing bars).
- React to positions and velocities every call (closed loop): e.g. switch lane when an enemy in your lane is close,
  steer toward the gap, release the button when the bar is long enough, aim at the nearest target and fire.
  Fixed rhythms that ignore the screen (click every 0.3 s whatever happens) are what lose games.
- Use s.mem for anything that spans several calls (how long a button has been held, which phase you are in).
- Measure, do not guess: if a timing or size matters, compute it from object positions and widths.
- If the score stalls or the game keeps ending, change the logic, not only the numbers.
- Return None on title, menu, pause and game-over screens and in situations your code does not cover.
- During play, keep sending inputs the game needs; "" means doing nothing this tick, which rarely scores.

Reply in exactly this format:
THINK: a few short lines of reasoning: what you control, what kills you or scores, what the objects list shows,
       why the current controller is or is not working
SCORE: only the number shown on the screen now (e.g. 120), or ?
NOTE: one line: what your new controller does
```python
def policy(s):
    ...
```'''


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
        raise ValueError('range too long for a 0.2 s policy')
    return r


_SAFE_NAMES = ['abs', 'min', 'max', 'len', 'sorted', 'sum', 'round', 'int', 'float', 'bool', 'str', 'list', 'dict',
               'tuple', 'set', 'enumerate', 'zip', 'any', 'all', 'isinstance', 'reversed', 'map', 'filter', 'divmod',
               'pow', 'None', 'True', 'False', 'Exception', 'ValueError', 'KeyError', 'IndexError', 'ZeroDivisionError']
_SAFE_BUILTINS = {n: getattr(builtins, n) for n in _SAFE_NAMES if hasattr(builtins, n)}
_SAFE_BUILTINS['range'] = _p_range
_BANNED_NAMES = {'eval', 'exec', 'open', 'compile', '__import__', 'getattr', 'setattr', 'delattr', 'globals',
                 'locals', 'vars', 'input', 'breakpoint', 'exit', 'quit', 'help', 'memoryview', 'type', 'object'}


def _validate_policy(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.While, ast.Global, ast.Nonlocal, ast.With,
                             ast.AsyncFunctionDef, ast.AsyncWith, ast.AsyncFor, ast.Await, ast.ClassDef)):
            return f'{type(node).__name__} is not allowed'
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            return f'attribute {node.attr} is not allowed'
        if isinstance(node, ast.Name) and (node.id in _BANNED_NAMES or node.id.startswith('__')):
            return f'name {node.id} is not allowed'
    if not any(isinstance(n, ast.FunctionDef) and n.name == 'policy' for n in tree.body):
        return 'no function named policy'
    return None


def _extract_code(text):
    m = re.search(r'```(?:python)?\s*\n(.*?)```', text, re.S)
    if m:
        return m.group(1)
    i = text.find('def policy')
    return text[i:] if i >= 0 else ''


class _Perception:
    """Objects and motion from the frame at 160x100, in a few milliseconds."""

    def __init__(self):
        self.prev = None
        self.prev_t = None
        self.prev_objs = []
        self.static = 0

    def update(self, frame, t):
        a = np.asarray(frame.resize((PSW, PSH), Image.BILINEAR), dtype=np.int16)
        q = (a // 32)
        key = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
        counts = np.bincount(key.ravel(), minlength=512)
        bgk = int(counts.argmax())
        bg_rgb = tuple(int(v) for v in a[key == bgk].mean(0)) if counts[bgk] else (0, 0, 0)
        objs = []
        if _ndi is not None:
            # Label each colour separately (up to 16 colours, 6 pieces each), so a small dot on a track or a coin
            # on a platform is its own object instead of merging with whatever non-background thing it touches.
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
                    col = np.median(a[sl][m], axis=0)      # median: edge blur from resizing does not tint it
                    objs.append(_O(x=int((xs.mean() + sl[1].start + 0.5) * 1000 / PSW),
                                   y=int((ys.mean() + sl[0].start + 0.5) * 1000 / PSH),
                                   w=int((sl[1].stop - sl[1].start) * 1000 / PSW),
                                   h=int((sl[0].stop - sl[0].start) * 1000 / PSH),
                                   area=float(sizes[idx]) / (PSW * PSH),
                                   r=int(col[0]), g=int(col[1]), b=int(col[2]), id=len(objs)))
            objs.sort(key=lambda o: -o.area)
            objs = objs[:48]
        moving, changed = [], 1.0
        if self.prev is not None:
            changed = float((np.abs(a - self.prev).sum(2) > 60).mean())
            dt = max(1e-3, t - self.prev_t) if self.prev_t is not None else 0.2
            # Track objects frame to frame: same colour, similar size; closest pairs are matched first.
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
            done_i, done_j = set(), set()
            for d, i, j in pairs:
                if i in done_i or j in done_j:
                    continue
                done_i.add(i)
                done_j.add(j)
                o, pv = objs[i], self.prev_objs[j]
                o.vx, o.vy = (o.x - pv.x) / dt, (o.y - pv.y) / dt
                if math.hypot(o.vx, o.vy) > 25:
                    moving.append(o)
        self.static = self.static + 1 if changed < 0.002 else 0
        self.prev, self.prev_t, self.prev_objs = a, t, objs
        return objs, moving, changed, bg_rgb, a.astype(np.uint8)


class _PolicyRun:
    def __init__(self, code, fn, el, score):
        self.code, self.fn = code, fn
        self.installed_el, self.score_at_install = el, score
        self.calls = self.inputs = self.defers = self.errors = self.overruns = 0
        self.err_streak = 0
        self.last_error = ''
        self.disabled = ''


class PolicyAgent(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.percep = _Perception()
        self.pmem = {}
        self.policy = None
        self.policy_hist = []          # (el, summary) of earlier policies this game
        self.policy_note = ''
        self.policy_err = ''           # last rejected policy and why, shown to the writer
        self.pol_future = None
        self.pol_t = None
        self.pol_last_cmd = ''
        self.p_state = None
        if not hasattr(self, 'pol_pool'):
            self.pol_pool = ThreadPoolExecutor(max_workers=1)
            self.score_pool = ThreadPoolExecutor(max_workers=1)
        # arbitration
        self.arb_reads = []            # (el, value, controller) from the dedicated score reader
        self.arb_gain = {'plain': [0.0, 0.0], 'policy': [0.0, 0.0]}   # summed score gain, seconds measured
        self.arb_start = None          # elapsed when the first trial phase began
        self.arb_choice = None         # controller chosen after the trials
        self.arb_other_at = None       # elapsed when the current re-check phase of the other controller began
        self.arb_next_check = None
        self.score_future = None
        self.score_t = None
        self.ctrl = 'plain'
        # stall mode
        self.st_best = None            # best score read so far
        self.st_rise_t = None          # elapsed of the last score rise (or game start)
        self.st_seen = 0               # number of arb_reads processed
        self.st_pol_since = None       # elapsed when the current policy try began
        self.st_plain_until = 0.0      # plain agent keeps control until this elapsed
        self.st_fails = 0
        self.st_log = []               # (elapsed, event) for the trace

    # ---- state for the policy --------------------------------------------------------------------------
    def _p_state(self, frame, el):
        objs, moving, changed, bg, small = self.percep.update(frame, el)
        s = _S()
        s.t, s.objs, s.moving, s.changed, s.static = el, objs, moving, changed, self.percep.static
        s.score = self.num_scores[-1][1] if self.num_scores else None
        s.last, s.frame, s.mem, s.bg = self.pol_last_cmd, small, self.pmem, bg
        return s

    def _objects_text(self, s):
        lines = [f'background rgb={s.bg}; screen changed {100 * s.changed:.1f}% since last call; static calls {s.static}']
        if s.moving:
            lines += ['moving: ' + '; '.join(repr(o) for o in s.moving[:8])]
        small = [o for o in s.objs if o.area < 0.01][:12]
        big = [o for o in s.objs if o.area >= 0.01][:8]
        lines += ['small objects: ' + ('; '.join(repr(o) for o in small) or 'none')]
        lines += ['large areas: ' + ('; '.join(repr(o) for o in big) or 'none')]
        return '\n'.join(lines)

    # ---- the writer (background) -----------------------------------------------------------------------
    def _policy_request(self, info, el, img):
        text = [self._brief(info)]
        if self.notes:
            text.append('Coach notes:\n' + self.notes)
        text.append(self._time(info, el))
        if self.scores:
            text.append('Score readings: ' + ', '.join(f'{t:.0f}s: {v}' for t, v in self.scores))
        if self.p_state is not None:
            text.append('What your code sees now:\n' + self._objects_text(self.p_state))
        p = self.policy
        if p is not None:
            stat = (f'Current controller (installed {el - p.installed_el:.0f} s ago): {p.calls} calls, {p.inputs} inputs, '
                    f'{p.defers} handed to the model, {p.errors} errors, {p.overruns} too slow')
            if p.disabled:
                stat += f'. It was SWITCHED OFF: {p.disabled}'
            if p.last_error:
                stat += f'. Last error: {p.last_error}'
            if p.score_at_install is not None and self.num_scores:
                stat += f'. Score when installed: {p.score_at_install:g}, now: {self.num_scores[-1][1]:g}'
            text.append(stat + '\n```python\n' + p.code[:2500] + '\n```')
        elif self.policy_err:
            text.append('Your last controller was rejected: ' + self.policy_err[:400])
        if self.policy_note:
            text.append('Your last note: ' + self.policy_note)
        if self.policy_hist:
            text.append('Earlier controllers this game: ' + ' | '.join(h for _, h in self.policy_hist[-3:]))
        text.append('Recent inputs (oldest first):\n' + self._log_text(6))
        text.append('Write the improved controller now.')
        return (SYSTEM_POLICY, [img], '\n'.join(text), 'THINK:', POLICY_MAX_TOKENS, 'policy')

    def _install(self, out, el):
        m = re.search(r'SCORE\s*:\s*([^\n]*)', out)
        if m and m.group(1).strip() not in ('', '?') and len(m.group(1).strip()) <= 24 and re.search(r'\d', m.group(1)):
            sc = m.group(1).strip()[:24]
            self.scores.append((el, sc))
            nv = _parse_num_score(sc)
            if nv is not None:
                self.num_scores.append((el, nv))
        m = re.search(r'NOTE\s*:\s*([^\n]*(?:\n(?!```)[^\n]*)?)', out)
        if m:
            self.policy_note = m.group(1).strip()[:300]
        code = _extract_code(out)
        if not code.strip():
            self.policy_err = 'no python code block in the reply'
            return False
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            self.policy_err = f'syntax error: {e}'
            return False
        bad = _validate_policy(tree)
        if bad:
            self.policy_err = bad
            return False
        ns = {'__builtins__': _SAFE_BUILTINS, 'np': np, 'math': math, 'dist': _p_dist, 'closest': _p_closest,
              'near': _p_near, 'color': _p_color, 'biggest': _p_biggest, 'inside': _p_inside, 'clamp': _clamp}
        try:
            exec(compile(tree, '<policy>', 'exec'), ns)
            fn = ns['policy']
            if self.p_state is not None:          # dry run on the current screen
                res = fn(self.p_state)
                if res is not None and not isinstance(res, str):
                    raise TypeError(f'policy returned {type(res).__name__}, not a str or None')
        except Exception as e:
            self.policy_err = f'{type(e).__name__}: {e}'[:300]
            return False
        if self.policy is not None:
            p = self.policy
            self.policy_hist.append((el, f'{p.calls} calls, {p.errors} errors'
                                         + (f', score {p.score_at_install:g}->{self.num_scores[-1][1]:g}'
                                            if p.score_at_install is not None and self.num_scores else '')))
        self.policy = _PolicyRun(code, fn, el, self.num_scores[-1][1] if self.num_scores else None)
        self.policy_err = ''
        return True

    def _maybe_write(self, info, el, frame):
        if self.pol_future is not None and self.pol_future.done():
            try:
                req_epoch, out = self.pol_future.result()
            except Exception as e:
                print('policy writer error:', repr(e)[:200])
                req_epoch, out = self.epoch, ''
            self.pol_future = None
            if req_epoch == self.epoch and out:
                self._install(out, el)
        if self.pol_future is not None or not MANAGER.ready():
            return
        since = None if self.pol_t is None else el - self.pol_t
        p = self.policy
        trouble = p is None or bool(p.disabled) or self._score_stalled() is not None
        if since is None or since >= POLICY_EVERY_S or (trouble and since >= POLICY_MIN_GAP_S):
            img = frame.copy()
            img.thumbnail((COACH_IMG_SIDE, COACH_IMG_SIDE))
            if GRID_OVERLAY:
                img = grid_overlay(img)
            req = self._policy_request(info, el, img)
            epoch = self.epoch

            def _run():
                return epoch, MANAGER.generate(*req, timeout=60)

            self.pol_future = self.pol_pool.submit(_run)
            self.pol_t = el

    # ---- arbitration: which controller plays now ---------------------------------------------------------
    def _read_score_async(self, el, frame):
        if self.score_future is not None and self.score_future.done():
            try:
                t_req, ctrl, out = self.score_future.result()
            except Exception:
                t_req, ctrl, out = None, None, ''
            self.score_future = None
            v = _parse_num_score((out or '').strip()[:24]) if out and re.search(r'\d', out or '') else None
            if v is not None and t_req is not None:
                if self.arb_reads:
                    t0, v0, c0 = self.arb_reads[-1]
                    if c0 == ctrl and t_req > t0:       # both readings inside the same controller's time
                        self.arb_gain[ctrl][0] += max(0.0, v - v0)
                        self.arb_gain[ctrl][1] += t_req - t0
                self.arb_reads.append((t_req, v, ctrl))
                self.num_scores.append((t_req, v))
        if self.score_future is not None or not MANAGER.ready():
            return
        if self.score_t is not None and el - self.score_t < SCORE_EVERY_S:
            return
        img = frame.copy()
        img.thumbnail((768, 768))
        ctrl, epoch = self.ctrl, self.epoch

        def _run():
            return el, ctrl, MANAGER.generate(SYSTEM_SCORE, [img], 'Score now:', '', 12, 'line', timeout=20)

        self.score_future = self.score_pool.submit(_run)
        self.score_t = el

    def _arb_rate(self, ctrl):
        g, d = self.arb_gain[ctrl]
        return g / d if d >= 3.0 else None

    def _arb_ctrl(self, el):
        if not ARB_ENABLE:
            return 'policy'
        if self.arb_start is None:
            self.arb_start = el
        t = el - self.arb_start
        if t < ARB_TRIALS * ARB_PHASE_S:                  # trials: plain, policy, plain, policy
            return 'plain' if int(t // ARB_PHASE_S) % 2 == 0 else 'policy'
        if self.arb_choice is None:
            rp, rq = self._arb_rate('plain'), self._arb_rate('policy')
            if rp is None and rq is None:
                self.arb_choice = 'plain'                 # no readable score: the plain agent is the safe default
            elif rq is None:
                self.arb_choice = 'plain'
            elif rp is None:
                self.arb_choice = 'policy'
            else:
                self.arb_choice = 'policy' if rq > rp else 'plain'
            self.arb_next_check = el + ARB_RECHECK_S
        if self.arb_other_at is not None:                 # a re-check phase of the other controller is running
            if el - self.arb_other_at < ARB_PHASE_S:
                return 'policy' if self.arb_choice == 'plain' else 'plain'
            self.arb_other_at = None
            rp, rq = self._arb_rate('plain'), self._arb_rate('policy')
            if rp is not None and rq is not None:
                self.arb_choice = 'policy' if rq > rp else 'plain'
            self.arb_next_check = el + ARB_RECHECK_S
        elif self.arb_next_check is not None and el >= self.arb_next_check:
            self.arb_other_at = el
            return 'policy' if self.arb_choice == 'plain' else 'plain'
        return self.arb_choice

    def _stall_update(self, el):
        if self.st_rise_t is None:
            self.st_rise_t = el
        while self.st_seen < len(self.arb_reads):
            t, v, _ = self.arb_reads[self.st_seen]
            self.st_seen += 1
            if self.st_best is None:
                self.st_best = v
            elif v > self.st_best:
                self.st_best, self.st_rise_t = v, t

    def _stall_ctrl(self, el):
        self._stall_update(el)
        if self.arb_start is None:
            self.arb_start = el
        p = self.policy
        ready = p is not None and not p.disabled
        if self.st_pol_since is not None:                  # policy is trying
            if not ready:
                self.st_pol_since = None
                self.st_plain_until = el + PLAIN_MIN_S
                self.st_log.append((el, 'policy off'))
                return 'plain'
            if self.st_rise_t > self.st_pol_since:          # it raised the score: keep it while it keeps doing so
                if el - self.st_rise_t < POLICY_TRY_S:
                    return 'policy'
                self.st_fails = 0
            elif el - self.st_pol_since < POLICY_TRY_S:
                return 'policy'
            else:
                self.st_fails += 1
            self.st_pol_since = None
            self.st_rise_t = el                             # the plain agent gets a fresh stall window
            self.st_plain_until = el + PLAIN_MIN_S * (2 ** min(self.st_fails, 3))
            self.st_log.append((el, f'back to plain (fails {self.st_fails})'))
            return 'plain'
        if (ready and el - self.arb_start >= STALL_WARMUP_S and el >= self.st_plain_until
                and self.st_best is not None and el - self.st_rise_t >= STALL_S):
            self.st_pol_since = el
            self.st_log.append((el, f'policy takes over (score {self.st_best:g} flat {el - self.st_rise_t:.0f} s)'))
            return 'policy'
        return 'plain'

    def _want_policy_code(self, el):
        if ARB_MODE != 'stall' or not ARB_ENABLE:
            return True
        if self.st_pol_since is not None or self.st_rise_t is None:
            return self.st_pol_since is not None
        return el - self.st_rise_t >= STALL_S / 2 and self.st_best is not None

    # ---- the fast loop ---------------------------------------------------------------------------------
    def _step(self, obs, tools):
        if not POLICY_ENABLE:
            return super()._step(obs, tools)
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        if el < self.last_elapsed - 0.5 or not hasattr(self, 'percep'):
            self._new_game()
        self.last_elapsed = el                     # so the base class does not start the game a second time
        info = getattr(obs, 'info', None) or {}
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        self.p_state = s = self._p_state(frame, el)
        if self._want_policy_code(el):
            self._maybe_write(info, el, frame)
        want = self._stall_ctrl(el) if (ARB_ENABLE and ARB_MODE == 'stall') else self._arb_ctrl(el)
        p = self.policy
        if want == 'policy' and p is not None and not p.disabled:
            self.ctrl = 'policy'
        else:
            self.ctrl = 'plain'
        if ARB_ENABLE:
            self._read_score_async(el, frame)
        if self.ctrl == 'plain' or s.static >= POLICY_STATIC_DEFER:
            return super()._step(obs, tools)
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)
        t0 = time.time()
        try:
            res = p.fn(s)
            p.err_streak = 0
        except Exception as e:
            p.errors += 1
            p.err_streak += 1
            p.last_error = f'{type(e).__name__}: {e}'[:200] + ' at ' + traceback.format_exc(limit=-1).splitlines()[-2].strip()[:80]
            if p.err_streak >= 3:
                p.disabled = '3 errors in a row'
            return super()._step(obs, tools)
        if time.time() - t0 > POLICY_CALL_BUDGET_S:
            p.overruns += 1
            if p.overruns >= 3:
                p.disabled = f'too slow ({1000 * (time.time() - t0):.0f} ms per call)'
        p.calls += 1
        if res is None:
            p.defers += 1
            return super()._step(obs, tools)
        self.last_elapsed = el
        self.steps += 1
        ops = parse_program(res) if isinstance(res, str) and res.strip() else []
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])
        if ops:
            comp = Compiler(W, H, self.table, self.pointer)
            action = comp.compile(ops, self.use_sequence)
            self.pointer = (comp.px, comp.py)
            p.inputs += 1
        else:
            action = Action('skip')
        cmd = fmt_program(ops) or 'none'
        self.pol_last_cmd = cmd
        self.mode = 'policy'
        self.last_tool, self.last_action = action.tool, f'[policy] {cmd}'
        self.log.append({'t': el, 'cmd': cmd, 'change': None, 'key': None})
        return action, POLICY_PAD


if POLICY_ENABLE:
    QwenAgent = PolicyAgent        # cell 18 builds MODEL_AGENT from this name
print('code-policy agent', 'on' if POLICY_ENABLE else 'off', '| arbitration', ('on, mode ' + ARB_MODE) if ARB_ENABLE else 'off')
