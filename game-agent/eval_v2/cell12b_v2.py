# ===================== 12b. Repeat breaker (added on top of GGA Agent 0.360+) =====================
# Traces of the 0.339 agent showed the model resending one timed program for minutes: bridge_the_gap retried
# `hold Mouse 400 530 1000` after every failed bridge, hyperspace clicked to a fixed rhythm. The built-in loop
# check misses these when the screen does change. From the REPEAT_LIMIT-th time the same program is sent within the
# last REPEAT_WINDOW inputs, its hold/wait/move durations are scaled by a factor that changes each time, so timing
# games search the timing instead of retrying it. (0.339 version: +0.044 offline over 3 seeds, +0.009 on the LB.)
from collections import Counter, deque

REPEAT_FIX = globals().get('REPEAT_FIX', True)
REPEAT_WINDOW = 8
REPEAT_LIMIT = 3
REPEAT_SCALES = (0.5, 1.6, 0.7, 1.3, 0.4, 1.9)


def _rb_scoring_up(self):
    ns = list(getattr(self, 'num_scores', []) or [])
    return len(ns) >= 2 and ns[-1][1] > ns[-2][1]


def _break_repeat(self, ops):
    if not REPEAT_FIX or not ops:
        return ops
    raw = fmt_program(ops)
    game = id(getattr(self, 'log', None))                  # _new_game makes a new log deque per game
    hist = self.__dict__.get('_rb_hist')
    if hist is None or self.__dict__.get('_rb_game') != game:
        hist = self._rb_hist = deque(maxlen=REPEAT_WINDOW)
        self._rb_game, self._rb_i = game, 0
    seen = sum(1 for c in hist if c == raw)
    hist.append(raw)
    if seen + 1 < REPEAT_LIMIT or _rb_scoring_up(self):
        return ops
    scale = REPEAT_SCALES[self._rb_i % len(REPEAT_SCALES)]
    self._rb_i += 1
    out = []
    for o in ops:
        o = dict(o)
        if o.get('op') in ('hold', 'wait', 'move', 'aim_motion', 'strafe_fire') and o.get('ms'):
            o['ms'] = int(min(3000, max(40, round(o['ms'] * scale))))
        out.append(o)
    return out


QwenAgent._break_repeat = _break_repeat
print('repeat breaker', 'on' if REPEAT_FIX else 'off')
