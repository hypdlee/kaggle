# ===================== 12d. Coach extras (after Daniel Franzen's ARC-AGI-3 write-up) =====================
# Three additions to the background coach, nothing else changes:
#  1. Scene changes (game over, level end, menu): the frame just before the change is kept and shown to the coach
#     on its next call, with the inputs that led to it and the instruction to find the cause and not replay them.
#  2. A difference image: the current game area with the pixels that changed in the last ~0.5 s tinted green,
#     so the coach sees what moves.
#  3. Lessons kept for the whole game: each LEARNED line the coach writes is kept (last 5) and shown back to it,
#     instead of being overwritten on every call.
from collections import deque

COACH_PLUS = globals().get('COACH_PLUS', True)
DIFF_GAP_S = 0.5          # the difference image compares NOW with the frame this long before
DIFF_THRESH = 40          # per-pixel max channel difference (0-255) counted as changed
EVENT_SHOW_S = 25.0       # a scene change is shown to the coach if it happened within this many seconds
LESSONS_KEEP = 5

SYSTEM_PLAN_PLUS = SYSTEM_PLAN.replace(
    'Reflect like a coach reviewing a replay:',
    'Some requests also include a frame from just BEFORE a big scene change and an image of NOW with recently '
    'changed pixels tinted green (what is moving); the text says which image is which. After a game over, find '
    'the cause in the BEFORE frame (what hit the player, what ran out, which input was wrong) and change the plan '
    'before that point: the game repeats, so replaying the same inputs fails the same way.\n'
    'Reflect like a coach reviewing a replay:')

_cp_orig_new_game = QwenAgent._new_game
_cp_orig_step = QwenAgent._step
_cp_orig_plan_request = QwenAgent._plan_request
_cp_orig_read_advice = QwenAgent._read_advice


def _cp_new_game(self):
    _cp_orig_new_game(self)
    self.cp_prev = None            # small grey copy of the previous frame
    self.cp_events = deque(maxlen=6)   # {'t', 'before' (jpeg), 'cmds', 'shown'}
    self.cp_lessons = deque(maxlen=LESSONS_KEEP)


def _cp_step(self, obs, tools):
    if COACH_PLUS:
        try:
            el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
            if el < self.last_elapsed - 0.5:
                pass                                  # a new game: _new_game resets our state inside _step
            elif getattr(self, 'cp_prev', None) is not None and self.frames:
                small = _small(Image.open(io.BytesIO(obs.image)).convert('RGB'))
                if float(np.abs(small - self.cp_prev).mean()) > BIG_CHANGE:
                    cmds = [e['cmd'] for e in list(self.log)[-3:]]
                    self.cp_events.append({'t': el, 'before': self.frames[-1][1], 'cmds': cmds, 'shown': False})
        except Exception as e:
            print('coach-plus event error:', repr(e)[:160])
    out = _cp_orig_step(self, obs, tools)
    if COACH_PLUS:
        try:
            self.cp_prev = self.prev_small
        except Exception:
            pass
    return out


def _cp_diff_image(self, el):
    frames = list(self.frames)
    if len(frames) < 2:
        return None
    now_t, now_j = frames[-1]
    older = [f for f in frames[:-1] if f[0] <= now_t - DIFF_GAP_S]
    then_t, then_j = older[-1] if older else frames[-2]
    a = np.asarray(Image.open(io.BytesIO(then_j)).convert('RGB'), dtype=np.int16)
    b = np.asarray(Image.open(io.BytesIO(now_j)).convert('RGB'), dtype=np.int16)
    if a.shape != b.shape:
        return None
    mask = np.abs(b - a).max(2) > DIFF_THRESH
    if mask.mean() < 0.0005:
        return None
    out = b.copy()
    out[mask] = (0.35 * b[mask] + 0.65 * np.array([0, 255, 0])).astype(np.int16)
    img = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    return self._view(img), now_t - then_t


def _cp_plan_request(self, info, el, refused):
    req = _cp_orig_plan_request(self, info, el, refused)
    if not COACH_PLUS:
        return req
    try:
        system, imgs, text, prefill, max_new, mode = req
        imgs = list(imgs)
        lines = [l for l in text.split('\n') if not l.startswith('Screenshots:')]
        ages = []
        frames = self._plan_images(el)                 # the same frames the original request used
        for t, _ in frames[:-1]:
            ages.append(f'{el - t:.0f} s ago')
        names = [f'screenshot {a}' for a in ages]
        extra_front, extra_text = [], []
        ev = next((e for e in reversed(self.cp_events) if not e['shown'] and el - e['t'] <= EVENT_SHOW_S), None)
        if ev is not None:
            ev['shown'] = True
            before = self._view(Image.open(io.BytesIO(ev['before'])).convert('RGB'))
            extra_front.append(before)
            names.insert(0, f'BEFORE: the last frame before a big scene change {el - ev["t"]:.0f} s ago')
            extra_text.append(
                f'A big scene change happened {el - ev["t"]:.0f} s ago (game over, level end or a menu). '
                f'Inputs just before it: {" | ".join(c[:70] for c in ev["cmds"]) or "none"}. If it was a game over, '
                'say in LEARNED what caused it, using the BEFORE frame, and plan differently; do not replay those inputs.')
        past = [e for e in self.cp_events if e is not ev]
        if past:
            extra_text.append('Earlier scene changes at: ' + ', '.join(f'{e["t"]:.0f}s' for e in past) + '.')
        diff = self._cp_diff_image(el)
        extra_mid = []
        if diff is not None:
            extra_mid.append(diff[0])
            names.append(f'NOW with the pixels that changed in the last {diff[1]:.1f} s tinted green')
        names.append('NOW (last)')
        if self.cp_lessons:
            extra_text.append('Your lessons so far this game (oldest first):\n' +
                              '\n'.join(f'  {t:.0f}s: {s}' for t, s in self.cp_lessons))
        new_imgs = extra_front + imgs[:-1] + extra_mid + imgs[-1:]
        lines += extra_text
        lines.append('Images in order: ' + '; '.join(f'({i + 1}) {n}' for i, n in enumerate(names)) + '.')
        return (SYSTEM_PLAN_PLUS, new_imgs, '\n'.join(lines), prefill, max_new, mode)
    except Exception as e:
        print('coach-plus request error:', repr(e)[:200])
        return req


def _cp_read_advice(self, out, el):
    _cp_orig_read_advice(self, out, el)
    if not COACH_PLUS:
        return
    m = re.search(r'LEARNED\s*:\s*(.*)', out or '')
    if m:
        s = m.group(1).strip()[:200]
        if s and all(s != x for _, x in self.cp_lessons):
            self.cp_lessons.append((el, s))


QwenAgent._new_game = _cp_new_game
QwenAgent._step = _cp_step
QwenAgent._plan_request = _cp_plan_request
QwenAgent._read_advice = _cp_read_advice
QwenAgent._cp_diff_image = _cp_diff_image
print('coach extras', 'on' if COACH_PLUS else 'off')
