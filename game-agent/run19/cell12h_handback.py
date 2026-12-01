# ===================== 12h. Reflexes or a controller that hands back (after ViCoR and AutoPILOT) =====================
# Needs cell 12g (the analyst). run16/17 let model-written Python play on its own and scored below the plain actor;
# so did "blind Python rules" in ViCoR (arXiv 2611.18723: 20.8% vs 31.9% for the model every step, 42.7% for its
# reflexes). Two fixes, one per mode:
#   H_MODE = 'reflex'   (ViCoR): the analyst writes when(s), which only decides WHEN to act and returns a short
#       instruction. When it fires, the fast actor acts at once (the running program is cut) with the instruction in
#       its prompt and the moving objects drawn on its screenshot (trail and predicted path). Between triggers the
#       0.360 actor plays as usual. The model still chooses every input.
#   H_MODE = 'rollback' (AutoPILOT, arXiv 2611.28202): the controller of 12g, but it returns control: it may return
#       "HANDOFF: reason"; it is switched off when the score has not risen for PROGRESS_S seconds; the best earlier
#       controller (the one that raised the score fastest) is put back instead, if there is one.
# Both: a scene change (most of the screen changes at once: death, new level, menu) wakes the analyst at once.
H_MODE = globals().get('H_MODE', 'reflex')
PROGRESS_S = float(globals().get('PROGRESS_S', 30.0))   # no score rise for this long: switch the controller/reflexes off
REFLEX_COOLDOWN_S = 0.6        # a reflex fires at most this often
WAKE_CHANGE = 0.4              # fraction of the screen changed in one tick that counts as a scene change
TRAIL_S = 0.6                  # length of the drawn trail / predicted path

REFLEX_API = '''when(s) is called at every decision point (5 times a second) on the CPU and must return within a few ms.
It decides WHEN the player must act and returns either None (nothing urgent) or ONE short instruction for the player,
e.g. "JUMP now: the gap is 0.3 s ahead", "STEER LEFT: enemy in your lane, 0.5 s to contact", "RELEASE: bar is full".
The player (a fast model that sees the screenshot) then acts at once, cutting what it was doing. Make it precise: fire
only when acting now matters, from positions, velocities and time-to-contact (distance / closing speed).
s (read only, except s.mem):
  s.t seconds since the game started; s.score last score reading or None
  s.objs objects (connected areas of one colour, background excluded, biggest first, up to 48)
  s.moving the objects in s.objs that moved since the last call, with velocity
  s.changed fraction of the screen changed since the last call; s.static calls in a row unchanged
  s.frame the game area as a numpy uint8 array (100, 160, 3); s.mem a dict kept between calls
Each object o: o.x, o.y (centre, 0-999 grid as on the screenshots), o.w, o.h, o.area, o.r, o.g, o.b, o.vx, o.vy
  (grid units per second). Helpers: dist, closest(objs, x, y), near(objs, x, y, r), color(objs, r, g, b, tol=60),
  biggest, inside(o, x1, y1, x2, y2), clamp; math and np. No imports, no while loops.'''

SYSTEM_REFLEX = f'''You are an expert video-game player and coach. A browser game you have never seen runs in real time for 10 minutes; its score is the best progress reached (dying costs nothing but time). A fast player model presses the buttons from screenshots but reacts 0.3 s late and does not know when the critical moments come. You make it react at the right moment by writing reflexes in Python, and you write the notes it plays by.

Every round you get: the brief and controls, screenshots of the game area (oldest first, the last is NOW; a green-tinted one marks what moved in the last 0.5 s), what the code perception sees, the score readings, how your reflexes are doing, and the recent inputs.

{REFLEX_API}

{TOOL_API}

How to work:
- Find out what the player controls and what kills it or scores, from the frames and with test code.
- Write reflexes for the moments where timing matters (dodge, jump, shoot, catch, release). Keep the notes for
  everything else: the player follows SCREEN/LEARNED/PLAN between reflexes.
- If the score stalls or the game keeps ending, find the cause and change the reflex or the plan.
- This is one conversation for the whole game; build on what you found in earlier rounds.

Reply format (after your reasoning), each on one line:
SCREEN: what is on screen now
SCORE: the score, money, distance or level shown now (number only), or ?
LEARNED: what you know so far about controls, rules, dangers and scoring
PLAN: what the player should do next (it reads this every step)
ACT: one command line for the player to play now
Then at most ONE code block:
  ```python run
  (test code; you will see its output)
  ```
or
  ```python when
  def when(s):
      ...
  ```
or no block to keep the current reflexes.'''

SYSTEM_ROLLBACK = SYSTEM_ANALYST.replace(
    'Return None for menus, title and game-over screens: the actor clicks through them.',
    'Return None for menus, title and game-over screens: the actor clicks through them. Return "HANDOFF: reason" '
    'when the situation is one your code was not written for; you are asked again at once. A controller is switched '
    f'off automatically when the score has not risen for {PROGRESS_S:.0f} s (your best earlier one comes back).')


def _draw_motion(img, moving, fbox_size=None):
    """Trail (where it came from) and predicted path of each moving object, on the actor's view."""
    try:
        d = ImageDraw.Draw(img)
        w, h = img.size
        for o in moving[:8]:
            x, y = o.x * w / 1000.0, o.y * h / 1000.0
            dx, dy = o.vx * TRAIL_S * w / 1000.0, o.vy * TRAIL_S * h / 1000.0
            d.line([(x - dx, y - dy), (x, y)], fill=(255, 220, 0), width=3)
            d.line([(x, y), (x + dx, y + dy)], fill=(255, 0, 255), width=2)
            r = max(4, int(0.01 * max(w, h)))
            d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 220, 0), width=2)
    except Exception:
        pass
    return img


class HandbackAgent(AnalystAgent):
    def _new_game(self):
        super()._new_game()
        self.rx_hint = None            # (instruction, el) waiting for the actor
        self.rx_last = -9.0
        self.rx_fires = 0
        self.handoff = ''
        self.best = None               # (gain per second, code, fn) of the best controller this game
        self.gate_log = []
        self.ctl_on_since = None       # when controllers/reflexes last took over from the plain actor
        self.block_until = -1.0        # after a switch-off, new ones wait this long (the actor plays meanwhile)

    # ---- prompts ---------------------------------------------------------------------------------------
    def _hist_msgs(self):
        msgs = super()._hist_msgs()
        msgs[0]['content'] = SYSTEM_REFLEX if H_MODE == 'reflex' else SYSTEM_ROLLBACK
        return msgs

    def _ctl_text(self, el):
        t = super()._ctl_text(el)
        if H_MODE == 'reflex':
            t = t.replace('Your controller', 'Your reflexes').replace('controller', 'reflex set')
            t += f'\nReflex fires this game: {self.rx_fires}.'
        if self.handoff:
            t += f'\nYour controller handed back: {self.handoff}'
            self.handoff = ''
        if self.gate_log:
            t += '\nAutomatic switches: ' + ' | '.join(self.gate_log[-3:])
        return t

    def _act_prompt(self, info, el, refused, skey):
        text = super()._act_prompt(info, el, refused, skey)
        h = self.rx_hint
        if h is not None and el - h[1] <= 0.6:
            text = text.replace('The screenshot is NOW. Your commands:',
                                f'REFLEX FIRED: {h[0][:160]}\nAct on it now. Yellow: where moving things came from; '
                                'magenta: where they are heading.\nThe screenshot is NOW. Your commands:')
        return text

    def _view(self, frame):
        img = super()._view(frame)
        h = self.rx_hint
        s = getattr(self, 'cur_state', None)
        if h is not None and s is not None and s.t - h[1] <= 0.6 and s.moving:
            img = _draw_motion(img, s.moving)
        return img

    # ---- installing code ---------------------------------------------------------------------------------
    def _apply(self, out, el):
        super()._apply(out, el)             # notes, score, ACT, and a policy block (rollback mode)
        if H_MODE == 'reflex':
            code = _block(out, 'when')
            if code:
                self._install_reflex(code, el)

    def _install_reflex(self, code, el):
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            self.ctl_err = f'syntax error: {e}'
            return
        bad = _validate(tree, False)
        if not bad and not any(isinstance(n, ast.FunctionDef) and n.name == 'when' for n in tree.body):
            bad = 'no function named when'
        if bad:
            self.ctl_err = bad
            return
        ns = _base_ns()
        try:
            exec(compile(tree, '<when>', 'exec'), ns)
            when = ns['when']
            if self.cur_state is not None:
                st = _S()
                st.__dict__.update(self.cur_state.__dict__)
                st.mem = {}
                r = when(st)
                if r is not None and not isinstance(r, str):
                    raise TypeError(f'when returned {type(r).__name__}, not a str or None')
        except Exception as e:
            self.ctl_err = f'{type(e).__name__}: {e}'[:300]
            return
        self._put(code, self._reflex_fn(when), el)

    def _install(self, code, el):
        if H_MODE == 'reflex':
            return                          # reflex mode installs no playing controller
        prev = self.ctl
        was_on = prev is not None and not prev.disabled
        super()._install(code, el)
        c = self.ctl
        if c is not None and c is not prev and not getattr(c, 'wrapped', False):
            c.fn, c.wrapped = self._handback_fn(c.fn), True
            self._activated(was_on, el)

    def _put(self, code, fn, el):
        c = self.ctl
        if c is not None:
            self._remember(c, el)
            self.ctl_hist.append(f'{el - c.installed:.0f}s: {c.calls} calls, {c.errors} errors')
        self.pmem = {}
        was_on = c is not None and not c.disabled
        self.ctl = _Controller(code, fn, el, self.num_scores[-1][1] if self.num_scores else None)
        self.ctl.wrapped = True
        self.ctl_err = ''
        self._activated(was_on, el)

    def _activated(self, was_on, el):
        if el < self.block_until:
            self.ctl.disabled = 'waiting'           # switched on by _gate when the pause is over
        elif not was_on or self.ctl_on_since is None:
            self.ctl_on_since = el

    # ---- wrappers run every tick -------------------------------------------------------------------------
    def _wake_check(self, s):
        if s.changed >= WAKE_CHANGE and self.an_future is None:
            self.an_next = min(self.an_next, s.t)

    def _reflex_fn(self, when):
        def fn(s):
            self._wake_check(s)
            r = when(s)
            if isinstance(r, str) and r.strip() and s.t - self.rx_last >= REFLEX_COOLDOWN_S:
                self.rx_hint, self.rx_last = (r.strip(), s.t), s.t
                self.rx_fires += 1
                self.commit_until = -1.0        # cut the running program: the actor acts on this tick
                for e in (self.next_entry, self.run_entry):
                    if e is not None:
                        e['commit'] = 0.0       # also when a program sent last tick would set a new commit window
            return None                         # the actor always plays; the reflex only times it
        return fn

    def _handback_fn(self, policy):
        def fn(s):
            self._wake_check(s)
            r = policy(s)
            if isinstance(r, str) and r.strip().upper().startswith('HANDOFF'):
                self.handoff = r.strip()[:200]
                if self.an_future is None:
                    self.an_next = min(self.an_next, s.t)
                return None
            return r
        return fn

    # ---- keep the best, switch off what does not work ----------------------------------------------------
    def _gain(self, c, el):
        sc = [v for t, v in self.num_scores if t >= c.installed]
        if c.score0 is None or not sc or el - c.installed < 1.0:
            return None
        return (max(sc) - c.score0) / (el - c.installed)

    def _remember(self, c, el):
        g = self._gain(c, el)
        if g is not None and g > 0 and (self.best is None or g > self.best[0]):
            self.best = (g, c.code, c.fn)

    def _gate(self, el):
        c = self.ctl
        if c is None:
            return
        if c.disabled == 'waiting':
            if el >= self.block_until:
                c.disabled, c.installed, self.ctl_on_since = '', el, el
            return
        if c.disabled or self.ctl_on_since is None or el - self.ctl_on_since < PROGRESS_S:
            return
        recent = [v for t, v in self.num_scores if t >= el - PROGRESS_S]
        before = [v for t, v in self.num_scores if t < el - PROGRESS_S]
        if not recent:
            return                              # no score readings: cannot judge, keep it
        base = max(before) if before else min(recent)
        if max(recent) > base:
            return
        self._remember(c, el)
        c.disabled = f'no score rise in {PROGRESS_S:.0f} s'
        self.block_until = el + PROGRESS_S / 2
        if self.best is not None and self.best[1] != c.code:
            g, code, fn = self.best
            self.ctl = _Controller(code, fn, el, self.num_scores[-1][1] if self.num_scores else None)
            self.ctl.wrapped = True
            self.ctl_on_since = el
            self.block_until = -1.0
            self.gate_log.append(f'{el:.0f}s: switched off (no progress), best earlier one restored')
        else:
            self.ctl_on_since = None
            self.gate_log.append(f'{el:.0f}s: switched off (no progress); the plain player plays for {PROGRESS_S / 2:.0f} s')
        if self.an_future is None:
            self.an_next = min(self.an_next, el)

    def _step(self, obs, tools):
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        if hasattr(self, 'an_hist') and el >= self.last_elapsed - 0.5:
            self._gate(el)
        return super()._step(obs, tools)


if ANALYST and H_MODE in ('reflex', 'rollback'):
    QwenAgent = HandbackAgent
print('handback agent, mode', H_MODE if ANALYST else 'off')
