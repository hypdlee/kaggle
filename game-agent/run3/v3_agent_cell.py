# ===================== 2c. AGENT v3: probe + genre controllers + score-driven learning =====================
# Runs on top of the v2 cell above (keeps its start step, frozen-screen breaker, prompt feedback and safety)
# and adds three layers for unseen games:
#   1. PROBE (code, ~2 s per keyboard game): holds nothing, then each movement key, and measures what changes.
#      Gives the keys that actually do something and a rough position of the player's sprite; both go into
#      Gemma's prompt.
#   2. GENRE ARMS: the brief picks a genre (clicker, racing, shooter, platformer, puzzle). Each genre adds
#      controller "arms" next to plain Gemma:
#        sustain : Gemma plays, and the genre's persistent input stays held under every reply
#                  (accelerate in racing, fire in shooters, forward in platformers)
#        reflex  : mouse-aim shooters: code aims the pointer at the biggest moving object every 200 ms and holds
#                  fire; Gemma picks the movement keys about once a second
#        clicker : code clicks the main target in fast bursts; Gemma picks the target and buys upgrades
#   3. SCORE LEARNING: Gemma reads the score off the screen every 6 s. Arms are tried in 20 s windows and the
#      one that raises the score fastest gets the most time (with regular re-tries). If the score cannot be read,
#      only plain Gemma (= v2) plays, so v3 never bets blindly. A flat score for 60 s tells Gemma to try
#      something bolder: only the best score of the 10 minutes counts, so risk is cheap.
# Every switch is in the block below; V3_ENABLE = False makes this exactly the v2 agent.
import io, math, re, time, traceback
import numpy as np
from PIL import Image
from gga.protocol import Action

V3_ENABLE = True
PROBE_ENABLE = True
SCORE_ENABLE = True
CONTROLLERS_ENABLE = True
PROBE_HOLD_STEPS = 2           # each probe input is held for 2 steps (400 ms)
PROBE_LIVE_FRAC = 0.002        # a key is live when it changes this share of cells more than doing nothing
SCORE_EVERY_S = 6.0            # game seconds between score readings
SCORE_GIVE_UP = 3              # this many unreadable answers in a row: pause reading ...
SCORE_RETRY_S = 45.0           # ... for this long, then try again
ARM_WINDOW_S = 20.0            # each arm plays this long before it is judged
EXPLORE_EVERY = 4              # every 4th window re-tries the least-tried arm
GUIDE_EVERY_S = 1.0            # reflex / clicker arms ask Gemma for guidance this often
CLICK_BURST = 6                # clicks per burst in the clicker arm (1.2 s)
BOLD_AFTER_S = 60.0            # best score flat this long: ask Gemma for a bolder strategy
REFLEX_MIN_CELLS = 3           # a moving object must cover at least this many grid cells to be aimed at
V3_LOG_LIMIT = 40              # per-game summary lines printed (also in the competition log)

GENRE_WORDS = {
    'clicker': r'\b(idle|clicker|tycoon|incremental|upgrades?|buy|shop|cookies?|earn)\b',
    'racing': r'\b(race|racing|drive|driving|car|steer|steering|laps?|track|road|lanes?)\b',
    'shooter': r'\b(shoot|shooter|shoots|fire|firing|aim|enemies|enemy|asteroids?|bullets?|guns?|kills?|destroy)\b',
    'platformer': r'\b(platforms?|platformer|jump|jumps|jumping|runner|obstacles?|gaps?)\b',
    'puzzle': r'\b(puzzles?|turn-based|turn based|match|grid|tiles?|cards?|board|sudoku|logic|words?|solve)\b',
}
NUMBER = re.compile(r'(-?\d[\d,\s]*(?:\.\d+)?)\s*([kKmMbB])?')
SCORE_RULES = ('You read numbers off game screenshots. Reply with ONLY the number that the brief calls the score '
               '(points, money, distance, level, ...), digits only, or ? if no such number is visible.')


def guess_genre(description, controls):
    text = f'{description} {controls}'.lower()
    counts = {g: len(re.findall(p, text)) for g, p in GENRE_WORDS.items()}
    best = max(counts, key=lambda g: counts[g])
    return best if counts[best] else 'other'


def parse_number(text):
    """'$1,250' -> 1250.0, '3.2k' -> 3200.0, '?' or no digits -> None."""
    m = NUMBER.search(text or '')
    if not m:
        return None
    digits = re.sub(r'[,\s]', '', m.group(1))
    try:
        value = float(digits)
    except ValueError:
        return None
    scale = {'k': 1e3, 'm': 1e6, 'b': 1e9}.get((m.group(2) or '').lower(), 1.0)
    return value * scale


def moving_blobs(a, b, min_cells=REFLEX_MIN_CELLS):
    """Connected regions of changed cells between two fine grids: [(cells, cx, cy)] with cx, cy in 0..1."""
    mask = np.abs(a - b) > CELL_DIFF
    h, w = mask.shape
    seen = np.zeros_like(mask)
    blobs = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack, cells = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(cells) >= min_cells:
            ys, xs = zip(*cells)
            blobs.append((len(cells), (sum(xs) / len(xs) + 0.5) / w, (sum(ys) / len(ys) + 0.5) / h))
    return sorted(blobs, reverse=True)


def sentence_keys(controls, words):
    """Keys named in the controls sentences that mention any of `words` (e.g. the fire or accelerate key)."""
    keys, mouse = [], False
    for sentence in re.split(r'(?<=[.;!?])\s+', controls or ''):
        low = sentence.lower()
        if not re.search(words, low):
            continue
        keys += [k for w, k in KEY_WORDS.items() if re.search(rf'\b{w}\b', low)]
        if re.search(r'\barrow', low):
            keys += [k for k, w in (('ArrowUp', 'up'), ('ArrowRight', 'right'), ('ArrowLeft', 'left'),
                                    ('ArrowDown', 'down')) if re.search(rf'\b{w}\b', low)]
        keys += [c.lower() for c in re.findall(r'(?<![A-Za-z])([A-Z])(?![A-Za-z])', sentence) if c not in 'AI']
        mouse |= bool(re.search(r'\b(click|mouse|button)\b', low))
    return list(dict.fromkeys(keys)), mouse


if getattr(Agent, '_is_router', False):        # cells ran out of order: build on the plain agent
    Agent = Agent._base
if getattr(Agent, '_is_v3', False):            # this cell ran before: build on v2 again
    Agent = Agent._v2
_AgentV2 = Agent


class Agent(_AgentV2):
    """v2 plus probe, genre arms and score-driven arm selection."""
    _is_v3 = True
    _v2 = _AgentV2

    # ---------------- per game ----------------
    def _new_game(self, info, brief_key):
        if getattr(self, 'v3_game_ready', False):
            self._v3_summary()
        super()._new_game(info, brief_key)
        self.genre = guess_genre(self.description, self.controls.text)
        c = self.controls
        keyboard = c.mentions_moves or not c.mouse
        self.probe_keys = list(c.moves) if (PROBE_ENABLE and keyboard) else []
        self.probe_phase = 0 if self.probe_keys else None   # None: no probe for this game
        self.probe_count = 0
        self.probe_start = None
        self.probe_base = None
        self.probe_masks = []
        self.live_keys = None
        self.avatar = None                                  # (x, y) on Gemma's 0-999 grid
        fire_keys, fire_mouse = sentence_keys(c.text, r'\b(fire|shoot|shoots|attack)\b')
        gas_keys, _ = sentence_keys(c.text, r'\b(accelerate|gas|throttle|drive|forward|thrust)\b')
        self.persist_keys, self.persist_buttons = [], []
        if self.genre == 'racing':
            self.persist_keys = gas_keys[:1] or [c.moves[2]]          # ArrowUp / w
        elif self.genre == 'shooter':
            if fire_keys:
                self.persist_keys = [k for k in fire_keys if k not in c.moves][:1]
            if fire_mouse and not self.persist_keys:
                self.persist_buttons = ['left']
        elif self.genre == 'platformer':
            self.persist_keys = [c.moves[1]]                          # ArrowRight / d
        self.arms = ['gemma']
        if V3_ENABLE and CONTROLLERS_ENABLE:
            if self.genre == 'clicker' and c.mouse:
                self.arms.append('clicker')
            if self.persist_keys or self.persist_buttons:
                self.arms.append('sustain')
            if self.genre == 'shooter' and self.persist_buttons and c.mouse:
                self.arms.append('reflex')
        self.arm = 'gemma'
        self.arm_since = None
        self.arm_windows = {a: 0 for a in self.arms}
        self.arm_rewards = {a: [] for a in self.arms}
        self.window_i = 0
        self.window_start_score = None
        self.window_max_score = None
        self.score = None
        self.best_score = None
        self.best_at = 0.0
        self.score_next_at = 2.0
        self.score_misses = 0
        self.score_readable = False
        self.guide_next_at = 0.0
        self.move_keys = []
        self.click_target = None
        self.burst_until = 0.0
        self.v3_game_ready = True

    def _v3_summary(self):
        if self.game > V3_LOG_LIMIT:
            return
        means = {a: (round(sum(r) / len(r), 2) if r else None) for a, r in self.arm_rewards.items()}
        print(f'[v3] game {self.game}: genre={self.genre} arms={self.arms} windows={self.arm_windows} '
              f'reward/s={means} best_score={self.best_score} readable={self.score_readable} '
              f'live_keys={self.live_keys} avatar={self.avatar}', flush=True)

    # ---------------- the hooks into v2 ----------------
    def _step(self, obs):
        self._obs = obs
        return super()._step(obs)

    def _gemma(self, frame, last, still_s, quiet_s, width, height):
        """v2 calls this as its policy; v3 decides here what actually plays this step."""
        if not V3_ENABLE:
            return super()._gemma(frame, last, still_s, quiet_s, width, height)
        elapsed = self.last_elapsed
        if self.probe_phase is not None:                      # 1. probe, once per keyboard game
            action = self._probe_step(width, height)
            if action is not None:
                return action
        if SCORE_ENABLE and elapsed >= self.score_next_at:    # 2. read the score (the running program plays on)
            self._read_score(frame, elapsed)
            self.stats['skip'] += 1
            return Action('skip')
        self._update_arm(elapsed)                             # 3. pick the arm, then let it play
        self.stats[f'arm_{self.arm}'] = self.stats.get(f'arm_{self.arm}', 0) + 1
        if self.arm == 'sustain':
            return self._sustain(frame, last, still_s, quiet_s, width, height)
        if self.arm == 'reflex':
            return self._reflex(frame, last, still_s, quiet_s, width, height, elapsed)
        if self.arm == 'clicker':
            return self._clicker(frame, last, still_s, quiet_s, width, height, elapsed)
        return super()._gemma(frame, last, still_s, quiet_s, width, height)

    def _prompt_text(self, last, still_s, quiet_s=0.0):
        text = super()._prompt_text(last, still_s, quiet_s)
        if not V3_ENABLE:
            return text
        extra = []
        if self.live_keys:
            extra.append(f'Keys that visibly do something in this game: {", ".join(self.live_keys)}.')
        if self.avatar:
            extra.append(f'Your character is probably near x={self.avatar[0]}, y={self.avatar[1]}.')
        if self.score is not None:
            extra.append(f'Score now: {self.score:g} (best so far: {self.best_score:g}).')
        if (self.best_score is not None and self.last_elapsed - self.best_at >= BOLD_AFTER_S):
            extra.append(f'Your best score has not improved for {self.last_elapsed - self.best_at:.0f} s. Only the '
                         'best score counts and losing a life costs little, so try a clearly different, bolder '
                         'strategy now.')
        if not extra:
            return text
        head, sep, tail = text.rpartition('Your action:')
        return head + '\n'.join(extra) + '\n' + sep + tail

    # ---------------- 1. probe ----------------
    # Phase 0 holds nothing (the baseline: what the game does on its own), phases 1.. hold one movement key each.
    # Every phase: send the input, wait one step for it to take effect, record, hold PROBE_HOLD_STEPS, measure,
    # then release and wait one step so the key does not bleed into the next phase.
    RELEASE = {'steps': [{'keys': [], 'buttons': [], 'duration_ms': 0}]}

    def _probe_step(self, width, height):
        fine = self.prev_fine
        self.probe_count += 1
        n = self.probe_count
        if n == 1:                                            # send this phase's input
            keys = [] if self.probe_phase == 0 else [self.probe_keys[self.probe_phase - 1]]
            self._record(f'probe: hold {keys[0] if keys else "nothing"} (chosen by code to learn the controls)')
            self.stats['probe'] = self.stats.get('probe', 0) + 1
            return Action('sequence', {'steps': [{'keys': keys, 'buttons': [], 'duration_ms': 0}]})
        if n == 2:                                            # the input is in effect now: start measuring
            self.probe_start = fine
            return Action('skip')
        if n < 2 + PROBE_HOLD_STEPS:
            return Action('skip')
        if n == 2 + PROBE_HOLD_STEPS:                         # measure, then release
            mask = np.abs(fine - self.probe_start) > CELL_DIFF
            if self.probe_phase == 0:
                self.probe_base = mask
            else:
                self.probe_masks.append((self.probe_keys[self.probe_phase - 1], mask))
            return Action('sequence', dict(self.RELEASE))
        self.probe_count, self.probe_start = 0, None          # one settle step after the release: next phase
        self.probe_phase += 1
        if self.probe_phase > len(self.probe_keys):
            self._probe_finish()
            return None                                       # probe done: this step goes to the arms
        return self._probe_step(width, height)

    @staticmethod
    def _dilate(mask):
        out = mask.copy()
        out[1:] |= mask[:-1]; out[:-1] |= mask[1:]; out[:, 1:] |= mask[:, :-1]; out[:, :-1] |= mask[:, 1:]
        return out

    def _probe_finish(self):
        base = self.probe_base if self.probe_base is not None else np.zeros_like(self.prev_fine, dtype=bool)
        live = [(key, mask) for key, mask in self.probe_masks if mask.mean() - base.mean() >= PROBE_LIVE_FRAC]
        self.live_keys = [key for key, _ in live]
        own = None
        if len(live) >= 2:            # the player changes the screen under several keys; drifting objects do not
            hits = sum(self._dilate(mask & ~base).astype(np.int32) for _, mask in live)
            own = hits >= 2
        elif len(live) == 1:
            own = live[0][1] & ~base
        if own is not None and own.any():
            ys, xs = np.nonzero(own)
            h, w = own.shape
            self.avatar = (int((xs.mean() + 0.5) / w * 999), int((ys.mean() + 0.5) / h * 999))
        self.probe_phase = None

    # ---------------- 2. score ----------------
    def _ask_text(self, frame, system, text, max_new_tokens=12):
        import torch
        frame = frame.copy()
        frame.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        messages = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]},
                    {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[frame], return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    def _read_score(self, frame, elapsed):
        self.score_next_at = elapsed + SCORE_EVERY_S
        try:
            value = parse_number(self._ask_text(frame, SCORE_RULES, f'Brief: {self.description}\nThe score:'))
        except Exception:
            value = None
            if self.errors < ERROR_LOG_LIMIT:
                self.errors += 1
                print('[v3] score read failed:\n' + traceback.format_exc(limit=2), flush=True)
        self.stats['score_read'] = self.stats.get('score_read', 0) + 1
        if value is None:
            self.score_misses += 1
            if self.score_misses >= SCORE_GIVE_UP:
                self.score_next_at = elapsed + SCORE_RETRY_S
                self.score_misses = 0
            return
        self.score_misses = 0
        self.score_readable = True
        self.score = value
        if self.best_score is None or value > self.best_score:
            self.best_score, self.best_at = value, elapsed
        if self.window_start_score is None:
            self.window_start_score = value
        self.window_max_score = value if self.window_max_score is None else max(self.window_max_score, value)

    # ---------------- 3. arms ----------------
    def _update_arm(self, elapsed):
        if self.arm_since is None:
            self.arm_since = elapsed
            return
        if elapsed - self.arm_since < ARM_WINDOW_S:
            return
        span = elapsed - self.arm_since
        if self.window_start_score is not None and self.window_max_score is not None:
            gain = max(0.0, self.window_max_score - self.window_start_score)
            self.arm_rewards[self.arm].append(gain / max(span, 1e-6))
        self.arm_windows[self.arm] += 1
        self.window_i += 1
        self.arm = self._next_arm()
        self.arm_since = elapsed
        self.window_start_score = self.score
        self.window_max_score = self.score
        self.guide_next_at = 0.0

    def _next_arm(self):
        if not self.score_readable or len(self.arms) == 1:
            return 'gemma'                                    # no reward signal: never bet on a controller blindly
        untried = [a for a in self.arms if not self.arm_rewards[a]]
        if untried:
            return untried[0]
        if self.window_i % EXPLORE_EVERY == 0:
            return min(self.arms, key=lambda a: (self.arm_windows[a], self.arms.index(a)))
        means = {a: sum(r) / len(r) for a, r in self.arm_rewards.items() if r}
        return max(self.arms, key=lambda a: (means.get(a, -1.0), -self.arms.index(a)))

    # sustain: Gemma plays, the genre's persistent input stays held under every reply
    def _sustain(self, frame, last, still_s, quiet_s, width, height):
        action = super()._gemma(frame, last, still_s, quiet_s, width, height)
        return self._with_persist(action, width, height)

    def _with_persist(self, action, width, height):
        keys, buttons = list(self.persist_keys), list(self.persist_buttons)
        p = action.params or {}
        if action.tool == 'sequence':
            steps = []
            for s in p.get('steps', []):
                s = dict(s)
                s['keys'] = list(dict.fromkeys(list(s.get('keys') or []) + keys))[:8]
                s['buttons'] = list(dict.fromkeys(list(s.get('buttons') or []) + buttons))
                steps.append(s)
            return Action('sequence', {'steps': steps}) if steps else action
        if action.tool == 'press_key' and isinstance(p.get('key'), str):
            k = p['key']
            return Action('sequence', {'steps': [
                {'keys': list(dict.fromkeys([k] + keys))[:8], 'buttons': buttons, 'duration_ms': 120},
                {'keys': keys, 'buttons': buttons, 'duration_ms': 0}]})
        if action.tool in ('click', 'move') and 'x' in p:
            first = {'keys': keys, 'buttons': list(dict.fromkeys(['left'] + buttons)) if action.tool == 'click'
                     else buttons, 'x': p['x'], 'y': p['y'], 'duration_ms': 100}
            return Action('sequence', {'steps': [first, {'keys': keys, 'buttons': buttons, 'x': p['x'],
                                                        'y': p['y'], 'duration_ms': 0}]})
        if action.tool == 'skip' and not self.history:
            return Action('sequence', {'steps': [{'keys': keys, 'buttons': buttons, 'duration_ms': 0}]})
        return action

    # reflex: code aims at the biggest moving object every step and holds fire; Gemma steers about once a second
    def _reflex(self, frame, last, still_s, quiet_s, width, height, elapsed):
        if elapsed >= self.guide_next_at:
            self.guide_next_at = elapsed + GUIDE_EVERY_S
            action = super()._gemma(frame, last, still_s, quiet_s, width, height)
            if action.tool == 'sequence' and action.params.get('steps'):
                self.move_keys = [k for k in action.params['steps'][0].get('keys') or [] if k in self.controls.moves]
            elif action.tool not in ('sequence', 'skip'):
                return action                                 # a click or key press Gemma wants: let it through
        target = self._reflex_target()
        step = {'keys': list(self.move_keys), 'buttons': ['left'], 'duration_ms': 0}
        if target is not None:
            step['x'] = min(max(round(target[0] * (width - 1)), 0), width - 1)
            step['y'] = min(max(round(target[1] * (height - 1)), 0), height - 1)
        return Action('sequence', {'steps': [step]})

    def _reflex_target(self):
        frames = _get(getattr(self, '_obs', None), 'frames') or []
        if len(frames) < 2:
            return None
        try:
            grids = []
            for item in frames[-2:]:
                jpeg = item[1] if isinstance(item, (tuple, list)) else item
                grids.append(grey_grids(Image.open(io.BytesIO(jpeg)).convert('RGB'))[1])
        except Exception:
            return None
        blobs = moving_blobs(grids[0], grids[1])
        if self.avatar:                                        # do not aim at yourself
            ax, ay = self.avatar[0] / 999, self.avatar[1] / 999
            blobs = [b for b in blobs if (b[1] - ax) ** 2 + (b[2] - ay) ** 2 > 0.01]
        return (blobs[0][1], blobs[0][2]) if blobs else None

    # clicker: Gemma picks the target (and buys upgrades), code clicks it in fast bursts
    def _clicker(self, frame, last, still_s, quiet_s, width, height, elapsed):
        if elapsed < self.burst_until:
            return Action('skip')                             # the burst program is still running
        if self.click_target is None or elapsed >= self.guide_next_at:
            self.guide_next_at = elapsed + 4 * GUIDE_EVERY_S
            action = super()._gemma(frame, last, still_s, quiet_s, width, height)
            p = action.params or {}
            if action.tool == 'click' and 'x' in p:
                self.click_target = (p['x'], p['y'])
            elif action.tool == 'sequence' and p.get('steps') and 'x' in p['steps'][0]:
                self.click_target = (p['steps'][0]['x'], p['steps'][0]['y'])
            return action                                     # Gemma's own move (often an upgrade) goes first
        self.burst_until = elapsed + CLICK_BURST * 0.2
        return click_burst(self.click_target[0], self.click_target[1], CLICK_BURST)


print(f'Agent v3 defined on top of v2 (V3_ENABLE={V3_ENABLE}). Gemma loaded:', globals().get('model') is not None)
