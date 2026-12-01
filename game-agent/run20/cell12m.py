# ===================== 12m. Replay what scores (added on top of GGA Agent 0.360+, nothing removed) =====================
# The 0.360 agent is left exactly as it is. Two small additions:
#  1. The coach (already called every ~15 s) also reports WHERE the score is shown (SCOREBOX). The CPU then watches
#     that small area every step: when its pixels change, the score changed. That gives a score event at 0.2 s
#     resolution with no extra model call.
#  2. Each actor command is credited when a score event follows it within ~0.2-1.5 s. Once one command clearly
#     scores more often than the rest, every other actor turn replays it at once instead of asking the model
#     (no 0.3-0.4 s model delay, and more of what works). If score events stop for EXPLOIT_STALE_S, replaying stops.
# With no score box, no score events or no clear winner, the agent is identical to the 0.360 notebook.
from collections import deque, defaultdict

REPLAY = globals().get('REPLAY', True)
EXPLOIT_SHARE = 0.5           # fraction of actor turns that replay the best command while it is ahead
EXPLOIT_STALE_S = 20.0        # stop replaying when no score event for this long
MIN_RUNS = 4                  # a command needs this many sends before it can be the best
CREDIT_WINDOW = (0.15, 1.5)   # a score event credits commands sent this many seconds before it
EVENT_DEBOUNCE_S = 0.35
NOISY_EVENTS_10S = 25         # more events than this in 10 s: the box shows a timer or animation, ignore it

def _replay_hooks_ok():
    """Turn the add-on off (agent = the 0.360 notebook exactly) if this agent cell is not the one it was written for."""
    try:
        import inspect
        need = {'_new_game': 1, '_read_advice': 3, '_update_crop': 4, '_send': 6, '_step': 3}
        for name, nargs in need.items():
            if len(inspect.signature(getattr(QwenAgent, name)).parameters) != nargs:
                return f'{name} signature'
        names = QwenAgent._step.__code__.co_names
        if 'MANAGER' not in names or 'SYSTEM_ACT' not in names or '_update_crop' not in names:
            return '_step body'
        if 'SCORE: the score, money or level shown, or ?' not in SYSTEM_PLAN:
            return 'SYSTEM_PLAN'
        for fn in ('fmt_program', 'parse_program'):
            if fn not in globals():
                return fn
        return None
    except Exception as e:
        return repr(e)[:80]


_why = _replay_hooks_ok() if REPLAY else None
if _why:
    print('replay add-on OFF, agent cell differs:', _why)
    REPLAY = False

if REPLAY:
    SYSTEM_PLAN = SYSTEM_PLAN.replace(
        'SCORE: the score, money or level shown, or ?',
        'SCORE: the score, money or level shown, or ?\n'
        'SCOREBOX: x1 y1 x2 y2, the box around the score NUMBER itself on the 0-999 grid (not a timer), or ?')


class _ProxyManager:
    """Stands in for MANAGER: an actor call while a replay is due returns the best command without the model."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def generate(self, system, images, text, prefill, max_new, mode, *a, **k):
        ag = _REPLAY_AGENT[0]
        if (ag is not None and system is SYSTEM_ACT and mode == 'line'
                and getattr(ag, 'rp_due', None)):
            cmd, ag.rp_due = ag.rp_due, None
            ag.rp_replays += 1
            ag.rp_was_replay = True
            return cmd
        return self.inner.generate(system, images, text, prefill, max_new, mode, *a, **k)


_REPLAY_AGENT = [None]


class ReplayAgent(QwenAgent):
    def _new_game(self):
        super()._new_game()
        _REPLAY_AGENT[0] = self
        self.rp_box = None            # score box in frame pixels
        self.rp_prev = None           # small grey copy of the score box
        self.rp_whole = None          # small copy of the whole frame (to skip scene changes)
        self.rp_events = deque(maxlen=400)
        self.rp_sends = deque(maxlen=400)   # (t, cmd)
        self.rp_runs = defaultdict(int)
        self.rp_hits = defaultdict(int)
        self.rp_due = None
        self.rp_turn = 0
        self.rp_replays = 0
        self.rp_noisy_until = -1.0
        self.rp_was_replay = False
        self.rp_rruns = defaultdict(int)    # replayed sends are tallied apart, so a replay cannot vote for itself
        self.rp_rhits = defaultdict(int)
        self.rp_banned = set()

    # coach reply: also the score box
    def _read_advice(self, out, el):
        super()._read_advice(out, el)
        if not REPLAY:
            return
        m = re.search(r'SCOREBOX\s*:\s*(\d+)[ ,]+(\d+)[ ,]+(\d+)[ ,]+(\d+)', out or '')
        if not m:
            return
        x1, y1, x2, y2 = (min(999, max(0, int(v))) for v in m.groups())
        if x2 - x1 < 5 or y2 - y1 < 5 or (x2 - x1) * (y2 - y1) > 250000:
            return
        fb = self.fbox
        if fb is None:
            if not self.frames:
                return
            W, H = Image.open(io.BytesIO(self.frames[-1][1])).size
            fb = (0, 0, W, H)
        fx0, fy0, fx1, fy1 = fb
        sx, sy = (fx1 - fx0) / 1000.0, (fy1 - fy0) / 1000.0
        pad_x, pad_y = 0.15 * (x2 - x1), 0.25 * (y2 - y1)
        box = (int(fx0 + (x1 - pad_x) * sx), int(fy0 + (y1 - pad_y) * sy),
               int(fx0 + (x2 + pad_x) * sx), int(fy0 + (y2 + pad_y) * sy))
        if box != self.rp_box:
            self.rp_box, self.rp_prev = box, None

    # every step the base decodes the frame and calls this: watch the score box
    def _update_crop(self, frame, W, H):
        super()._update_crop(frame, W, H)
        if not REPLAY or self.rp_box is None:
            return
        try:
            el = self.last_elapsed
            whole = np.asarray(frame.convert('L').resize((40, 25)), dtype=np.float32)
            scene = self.rp_whole is not None and float(np.abs(whole - self.rp_whole).mean()) > 25.0
            self.rp_whole = whole
            x0, y0, x1, y1 = self.rp_box
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(frame.size[0], x1), min(frame.size[1], y1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                return
            crop = frame.crop((x0, y0, x1, y1)).convert('L')
            k = max(1.0, max(crop.size[0] / 400.0, crop.size[1] / 150.0))
            if k > 1.0:
                crop = crop.resize((max(4, int(crop.size[0] / k)), max(4, int(crop.size[1] / k))))
            a = np.asarray(crop, dtype=np.float32)
            prev, self.rp_prev = self.rp_prev, a
            if prev is None or scene or prev.shape != a.shape:
                return
            n = int((np.abs(a - prev) > 50).sum())
            if max(8, 0.002 * a.size) <= n <= 0.6 * a.size:
                if self.rp_events and el - self.rp_events[-1] < EVENT_DEBOUNCE_S:
                    return
                self.rp_events.append(el)
                recent = sum(1 for t in self.rp_events if t >= el - 10.0)
                if recent > NOISY_EVENTS_10S:
                    self.rp_noisy_until = el + 30.0
                    return
                if el < self.rp_noisy_until:
                    return
                lo, hi = el - CREDIT_WINDOW[1], el - CREDIT_WINDOW[0]
                for cmd, rep in {(c, r) for t, c, r in self.rp_sends if lo <= t <= hi}:
                    (self.rp_rhits if rep else self.rp_hits)[cmd] += 1
        except Exception as e:
            print('replay watch error:', repr(e)[:120])

    def _send(self, ops, W, H, el, skey):
        action = super()._send(ops, W, H, el, skey)
        if REPLAY and self.mode in ('act', 'repeat') and ops:
            cmd = fmt_program(ops)
            rep, self.rp_was_replay = self.rp_was_replay, False
            self.rp_sends.append((el, cmd, rep))
            (self.rp_rruns if rep else self.rp_runs)[cmd] += 1
        self.rp_was_replay = False
        return action

    def _best(self, el):
        if not self.rp_events or el - self.rp_events[-1] > EXPLOIT_STALE_S or el < self.rp_noisy_until:
            return None
        runs = sum(self.rp_runs.values())
        if runs < 12 or len(self.rp_events) < 4 or len(self.rp_runs) < 2:
            return None
        p0 = min(0.95, max(0.02, sum(self.rp_hits.values()) / runs))   # chance any command is followed by a score event
        best, bz = None, 0.0
        for cmd, n in self.rp_runs.items():
            if n < MIN_RUNS or cmd in self.rp_banned:
                continue
            rn = self.rp_rruns.get(cmd, 0)
            if rn >= 10 and self.rp_rhits.get(cmd, 0) / rn < p0:   # replaying it did not pay: stop for this game
                self.rp_banned.add(cmd)
                continue
            h = self.rp_hits.get(cmd, 0)
            z = (h - n * p0) / (n * p0 * (1 - p0)) ** 0.5
            if z > bz and h / n >= 1.4 * p0:
                best, bz = cmd, z
        # one command must score clearly more often than the average command (not luck, not a ticking timer)
        return best if bz >= 3.0 else None

    def _step(self, obs, tools):
        if REPLAY and hasattr(self, 'rp_sends'):
            el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
            if el >= self.last_elapsed - 0.5:
                best = self._best(el)
                self.rp_turn += 1
                # the proxy uses it only if the base decides to ask the actor this step
                self.rp_due = best if (best and self.rp_turn % int(round(1 / EXPLOIT_SHARE)) == 0) else None
        out = super()._step(obs, tools)
        self.rp_due = None
        return out


if REPLAY:
    MANAGER = _ProxyManager(MANAGER)
    QwenAgent = ReplayAgent
print('replay what scores', 'on' if REPLAY else 'off')
if REPLAY:
    with contextlib.suppress(Exception):
        MANAGER.timing['PLAN_MAX_TOKENS'] = max(MANAGER.timing['PLAN_MAX_TOKENS'], 280)   # room for the SCOREBOX line
if REPLAY and 'MODEL_AGENT' in globals():
    MODEL_AGENT = QwenAgent   # this cell may sit after cell 18, which bound the model slot to the old class
