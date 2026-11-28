# ===================== 12b. Repeat breaker (added on top of GGA Agent 0.339+) =====================
# Traces showed the model resending one timed program for minutes: bridge_the_gap retried `hold Mouse 400 530 1000`
# after every failed bridge, hyperspace clicked to a fixed rhythm, a sliding puzzle looped four clicks. The built-in
# loop check misses these because the screen does change. This cell:
#  - counts the exact program the model sends; from its REPEAT_LIMIT-th time within the last REPEAT_WINDOW inputs,
#    scales its hold/wait/move durations by a factor that changes each time, so timing games search the timing
#    instead of retrying it (skipped while the score is rising, so a working tactic is left alone);
#  - when the score has stalled, tells the model in its prompt which input it keeps repeating and to change it.
from collections import Counter, deque

REPEAT_FIX = True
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
    hist = self.__dict__.get('_rb_hist')
    if hist is None or self.__dict__.get('_rb_epoch') != self.epoch:   # new game: fresh history
        hist = self._rb_hist = deque(maxlen=REPEAT_WINDOW)
        self._rb_epoch, self._rb_i = self.epoch, 0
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


_rb_orig_warnings = QwenAgent._warnings


def _rb_warnings(self, refused, skey, for_coach=False):
    w = _rb_orig_warnings(self, refused, skey, for_coach)
    hist = list(self.__dict__.get('_rb_hist') or [])
    if REPEAT_FIX and hist and self.__dict__.get('_rb_epoch') == self.epoch and self._score_stalled() is not None:
        top, cnt = Counter(hist).most_common(1)[0]
        if cnt >= REPEAT_LIMIT and top:
            note = (f"You sent '{top[:70]}' {cnt} times in your last {len(hist)} inputs and the score has not moved. "
                    'Do not send it again: change the timing numbers, the position, or the input.')
            w = f'{w}\n{note}' if w else note
    return w


QwenAgent._break_repeat = _break_repeat
QwenAgent._warnings = _rb_warnings
print('repeat breaker on' if REPEAT_FIX else 'repeat breaker off')
