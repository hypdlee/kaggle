# ===================== HIDDEN-GAME AGENT v2 (replaces the "2. Gemma agent" code cell) =====================
# Drop-in for the Gemma cell of the "GGA Public Solver" notebook (or the host starter): it defines `Agent` with
# step(obs, tools) and uses the `model` and `processor` the setup cell loaded. Only hidden games reach it there.
#
# What it adds to the starter's one-action-per-screenshot Gemma loop:
#   1. No artificial wait: replies go out as soon as Gemma is done (measured on the board: 0.093 -> 0.138 with 2.).
#   2. Start step in code: a still opening / game-over screen gets the start inputs named in the brief.
#   3. Fine-grained change detection (160x100 cells), so a one-tile move in a turn-based game counts as a change
#      and a truly dead screen is told apart from quiet gameplay.
#   4. Feedback in the prompt: what the last actions did on screen, refusal reasons, "the screen is still".
#   5. Frozen-screen breaker, time based with back-off (6 probes, then one every 10 s), so it cannot spam a puzzle.
#   6. `clicks` macro: n fast clicks in one reply, for games where click rate is the score.
#   7. Safety: any error plays `skip`; Gemma failing 10 times in a row hands over to a brief-driven heuristic.
import io, json, random, re, time, traceback
import numpy as np
from PIL import Image
from gga.protocol import Action

# ---------------- tuning, in one block ----------------
IMAGE_SIDE = 768            # frame size shown to Gemma
MAX_NEW_TOKENS = 64         # a reply is about 14 tokens; this is only a ceiling
ENABLE_MACROS = True        # False: Gemma only gets the starter's four tools
DIFF_SIZE = (64, 40)        # coarse grey grid: "is this the opening screen", tolerant of blinking text
FINE_SIZE = (160, 100)      # fine grey grid: "did anything at all change"
CELL_DIFF = 0.08            # a fine cell changed when its brightness moved by this much (0..1)
FINE_MIN_FRAC = 0.0004      # fewer changed cells than this share (6 of 16,000): nothing changed
FINE_BIG_FRAC = 0.02        # more than this share: the screen changed a lot
STATIC_DIFF = 0.004         # coarse mean change below this between two steps: the screen stood still
MENU_DIFF = 0.04            # coarse distance to the opening screen below this: it is the opening screen again
BLANK_STD = 0.02            # a frame flatter than this is blank / loading
OBSERVE_S = 1.0             # each game starts with this long of just watching (is the first screen still?)
OPENING_WINDOW_S = 8.0      # the opening screen is the first still, non-blank screen inside this time
MENU_STILL_STEPS = 2        # the start step begins only on a screen that stood still this many steps
MENU_MOVING_STEPS = 3       # on a menu, this many moving steps in a row means the game has started
START_EVERY = 2             # steps between start inputs (400 ms for the game to react)
MENU_PATIENCE_S = 6.0       # stop the start step after this long on one screen (it may be still gameplay)
MENU_BUDGET_S = 24.0        # start-step time per game that did not lead anywhere; quick successful starts are free
QUICK_START_S = 3.0         # leaving the menu within this time counts as a successful start
STILL_HINT_S = 3.0          # nothing changed this long: tell Gemma
QUIET_HINT_S = 6.0          # almost nothing changed this long (blinking text, tiny moves): a softer note
QUIET_FRAC = 0.002          # ... 'almost nothing' = fewer fine cells changed than this share (about 32 of 16,000)
STILL_FORCE_S = 8.0         # nothing changed this long: code injects a different input
FORCE_GAP_S = 1.0           # ... one per second for the first FORCE_BURST inputs
FORCE_BURST = 6
FORCE_SLOW_GAP_S = 10.0     # ... then one every 10 s, so a slow puzzle is not flooded
HEURISTIC_SWITCH = 5        # heuristic policy: a new input every 5 steps (1 s)
HISTORY = 3                 # past actions (with what they did) shown to Gemma
CLICKS_MAX = 15             # most clicks in one `clicks` macro (100 ms down, 100 ms up: 3 s)
GEMMA_MAX_FAILURES = 10     # this many Gemma failures in a row: heuristic policy for the rest of the run
MACRO_MAX_REFUSALS = 2      # the game refused this many macro programs: stop offering the macro
ERROR_LOG_LIMIT = 20
START = '{"tool":"'         # the reply's first characters are written for Gemma, so it names a tool at once

RULES_HEAD = '''You play a real-time browser game from screenshots. The game keeps running while you decide.
Goal: the highest score described in the brief. Reply with one JSON action:

{"tool":"click","params":{"x":500,"y":500}}
    left click at x, y
{"tool":"move","params":{"x":500,"y":500}}
    move the pointer to x, y without clicking
{"tool":"press_key","params":{"key":"Space"}}
    press a key once
{"tool":"sequence","params":{"steps":[{"keys":["w","a"],"buttons":["left"],"x":500,"y":500,"duration_ms":0}]}}
    keep these keys and the left mouse button down, with the pointer at x, y, until your next action
    (keys or buttons may be empty lists)
'''
RULES_MACRO = '''{"tool":"clicks","params":{"x":500,"y":500,"n":8}}
    n fast left clicks at x, y; only when clicking the same spot many times is what scores
'''
RULES_TAIL = '''
Coordinates are on a 0-999 grid over the image: x from 0 (left edge) to 999 (right edge), y from 0 (top edge)
to 999 (bottom edge). If a menu or game-over screen shows, start the game the way the brief or the screen says.
If an action is reported as having changed nothing, do not repeat it: choose a different one.'''

MODEL_TOOLS = {'click', 'move', 'press_key', 'sequence', 'clicks', 'skip'}

# ---------------- small helpers ----------------
def _get(obj, name, default=None):
    """Read a field from a dict or an object, whichever the harness gives."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def grey_grids(image):
    grey = image.convert('L')
    coarse = np.asarray(grey.resize(DIFF_SIZE, Image.BILINEAR), dtype=np.float32) / 255.0
    fine = np.asarray(grey.resize(FINE_SIZE, Image.BILINEAR), dtype=np.float32) / 255.0
    return coarse, fine


def frame_diff(a, b):
    return float(np.abs(a - b).mean())


def changed_frac(a, b):
    return float((np.abs(a - b) > CELL_DIFF).mean())


def effect_words(frac):
    if frac < FINE_MIN_FRAC:
        return 'changed nothing on screen'
    return 'changed the screen a little' if frac < FINE_BIG_FRAC else 'changed the screen'


def to_pixels(params, width, height):
    """Gemma's 0-999 grid to game pixels, for click/move and every sequence step."""
    targets = [params]
    steps = params.get('steps')
    if isinstance(steps, list):
        params['steps'] = steps = [s for s in steps if isinstance(s, dict)][:200]
        targets += steps
    for target in targets:
        if 'x' in target or 'y' in target:
            x = int(float(target.get('x', 500)))
            y = int(float(target.get('y', 500)))
            target['x'] = min(max(x, 0), 999) * (width - 1) // 999
            target['y'] = min(max(y, 0), 999) * (height - 1) // 999
    return params


def press(key):
    return Action('press_key', {'key': key})


def click(fx, fy, width, height):
    return Action('click', {'x': round(fx * (width - 1)), 'y': round(fy * (height - 1))})


def hold(keys, width, height, buttons=(), at=None):
    step = {'keys': list(keys), 'buttons': list(buttons), 'duration_ms': 0}
    if at is not None:
        step['x'], step['y'] = round(at[0] * (width - 1)), round(at[1] * (height - 1))
    return Action('sequence', {'steps': [step]})


def click_burst(x, y, n):
    """n clicks at pixel x, y as one sequence program: 100 ms down, 100 ms up."""
    steps = []
    for _ in range(n):
        steps.append({'keys': [], 'buttons': ['left'], 'x': x, 'y': y, 'duration_ms': 100})
        steps.append({'keys': [], 'buttons': [], 'x': x, 'y': y, 'duration_ms': 100})
    return Action('sequence', {'steps': steps})


# ---------------- reading the controls text (works on any game) ----------------
KEY_WORDS = {'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter',
             'shift': 'Shift', 'escape': 'Escape', 'esc': 'Escape', 'tab': 'Tab'}
START_WORDS = r'\b(start|begin|play|restart|again|continue|launch|resume|retry|new game)\b'
CENTRE_CLICKS = [(0.5, y / 100) for y in range(20, 93, 6)]
SIDE_CLICKS = [(x / 100, y / 100) for x in (30, 70) for y in range(20, 93, 6)]
FEW_CLICKS = [(0.5, 0.5), (0.5, 0.62), (0.5, 0.74)]


class Controls:
    def __init__(self, text):
        self.text = text or ''
        low = self.text.lower()
        sentences = re.split(r'(?<=[.;!?])\s+', self.text)
        start_keys, other_keys, self.click_to_start = [], [], False
        for sentence in sentences:
            s = sentence.lower()
            found = [k for w, k in KEY_WORDS.items() if re.search(rf'\b{w}\b', s)]
            found += [c.lower() for c in re.findall(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", sentence)
                      if c not in 'AI' or re.search(rf'\b(press|key)\s+{c}\b', sentence)]
            if re.search(START_WORDS, s):
                start_keys.extend(found)
                self.click_to_start |= bool(re.search(r'\b(click|tap|button)', s))
            else:
                other_keys.extend(found)
        if 'any key' in low:
            start_keys.append('Space')
        self.named_start_keys = list(dict.fromkeys(start_keys))
        self.start_keys = list(dict.fromkeys(start_keys + ['Space', 'Enter']))
        self.action_keys = list(dict.fromkeys(k for k in other_keys if k not in ('Escape', 'Tab')))
        if 'arrow' in low or 'wasd' not in low:
            self.moves = ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown']
        else:
            self.moves = ['a', 'd', 'w', 's']
        self.mouse = bool(re.search(r'\b(click|mouse|pointer|hover|drag|cursor|tap)', low))
        self.mentions_moves = bool(re.search(r'\b(arrow|wasd|move|steer|left|right|jump)\b', low))

    def start_candidates(self, width, height):
        """Inputs that may start or restart a game, most likely first, following what the brief says."""
        named = [('press ' + k, press(k)) for k in self.named_start_keys]
        generic = [('press ' + k, press(k)) for k in ('Space', 'Enter') if k not in self.named_start_keys]
        spots = CENTRE_CLICKS + SIDE_CLICKS if (self.mouse or self.click_to_start) else FEW_CLICKS
        clicks = [(f'click {fx:.2f},{fy:.2f}', click(fx, fy, width, height)) for fx, fy in spots]
        if self.click_to_start and not self.named_start_keys:
            return clicks[:len(CENTRE_CLICKS)] + generic + clicks[len(CENTRE_CLICKS):]
        return named + generic + clicks

    def explore_candidates(self, width, height):
        """A varied set of inputs for when nothing seems to work, and for the heuristic policy."""
        out = []
        if self.mentions_moves or not self.mouse:
            out += [('hold ' + k, hold([k], width, height)) for k in self.moves]
        out += [('press ' + k, press(k)) for k in self.action_keys[:4]]
        out += [('hold ' + self.moves[1] + '+Space', hold([self.moves[1], 'Space'], width, height))]
        if self.mouse:
            out += [(f'click {fx},{fy}', click(fx, fy, width, height))
                    for fx in (0.25, 0.5, 0.75) for fy in (0.3, 0.5, 0.7)]
        return out

    def unstick_candidates(self, width, height):
        """For a dead screen: restart inputs first (it is often a game-over screen), then exploration."""
        return self.start_candidates(width, height)[:4] + self.explore_candidates(width, height)


# ---------------- the agent ----------------
class Agent:
    def __init__(self):
        self.model, self.processor = globals().get('model'), globals().get('processor')
        self.game = 0
        self.brief_key = None
        self.last_elapsed = float('inf')
        self.thought_s = 0.0
        self.last_reply = ''
        self.errors = 0
        self.gemma_failures = 0
        self.macros = bool(ENABLE_MACROS)
        self.macro_refusals = 0
        self.stats = {'gemma': 0, 'start': 0, 'force': 0, 'heuristic': 0, 'skip': 0, 'macro': 0, 'error': 0}

    # The starter's demo cells read agent.last_action (the last Gemma reply); keep that name working.
    @property
    def last_action(self):
        return self.last_reply or 'none'

    # ---- per-game state ----
    def _new_game(self, info, brief_key):
        self.game += 1
        self.brief_key = brief_key
        self.rng = random.Random(1000 + self.game)          # deterministic: same run, same score
        self.controls = Controls(brief_key[1])
        self.description = brief_key[0]
        self.steps = 0
        self.prev_coarse = self.prev_fine = None
        self.opening = None
        self.static_steps = 0                               # coarse stillness, in steps (menu logic)
        self.moving_steps = 0
        self.still_since = None                             # fine stillness, as game time (stuck logic)
        self.quiet_since = None                             # coarse stillness, as game time (soft hint)
        self.on_menu = False
        self.menu_since = 0.0
        self.menu_given_up = False
        self.menu_used_s = 0.0
        self.start_i = 0
        self.worked = None                                  # the start input that got us off the menu last time
        self.last_start = None
        self.force_i = 0
        self.forced_in_episode = 0
        self.next_force_at = 0.0
        self.heur_choice = None
        self.history = []                                   # [label, effect or None], newest last
        self.last_was_macro = False

    def _record(self, label, macro=False):
        self.history.append([label, None])
        del self.history[:-(HISTORY + 1)]
        self.last_was_macro = macro

    # ---- the public entry point: never raises ----
    def step(self, obs, tools):
        t0 = time.time()
        try:
            action = self._step(obs)
        except Exception:
            self.stats['error'] += 1
            if self.errors < ERROR_LOG_LIMIT:
                self.errors += 1
                print('[agent] step error:\n' + traceback.format_exc(limit=3), flush=True)
            action = Action('skip')
        self.thought_s = time.time() - t0
        return action

    def _step(self, obs):
        info = _get(obs, 'info', {}) or {}
        elapsed = float(_get(obs, 'elapsed_s', 0.0) or 0.0)
        brief_key = (str(_get(info, 'description', '') or ''), str(_get(info, 'controls', '') or ''))
        if elapsed < self.last_elapsed or brief_key != self.brief_key:   # the clock restarted or the brief changed
            self._new_game(info, brief_key)
        self.last_elapsed = elapsed
        self.steps += 1
        width = int(_get(info, 'width', 0) or 0)
        height = int(_get(info, 'height', 0) or 0)

        frame = Image.open(io.BytesIO(_get(obs, 'image'))).convert('RGB')
        if not width or not height:
            width, height = frame.size
        coarse, fine = grey_grids(frame)

        # ---- what changed since the last step ----
        if self.prev_fine is not None:
            frac = changed_frac(fine, self.prev_fine)
            if self.history and self.history[-1][1] is None:
                self.history[-1][1] = effect_words(frac)
            if frac < FINE_MIN_FRAC:
                if self.still_since is None:
                    self.still_since = elapsed
            else:
                self.still_since, self.forced_in_episode = None, 0
            if frame_diff(coarse, self.prev_coarse) < STATIC_DIFF:
                self.static_steps, self.moving_steps = self.static_steps + 1, 0
            else:
                self.static_steps, self.moving_steps = 0, self.moving_steps + 1
            # the "barely changed" hint uses the fine grid: a small moving sprite is gameplay, not a stuck screen
            if frac < QUIET_FRAC:
                if self.quiet_since is None:
                    self.quiet_since = elapsed
            else:
                self.quiet_since = None
        self.prev_coarse, self.prev_fine = coarse, fine
        still_s = 0.0 if self.still_since is None else elapsed - self.still_since
        quiet_s = 0.0 if self.quiet_since is None else elapsed - self.quiet_since

        # ---- a refused macro program: after two, stop offering the macro ----
        last = _get(obs, 'last_action')
        if self.last_was_macro and last is not None and _get(last, 'ok', True) is False:
            self.macro_refusals += 1
            if self.macro_refusals >= MACRO_MAX_REFUSALS and self.macros:
                self.macros = False
                print('[agent] the clicks macro was refused twice; it is switched off.', flush=True)
        self.last_was_macro = False

        # ---- the opening screen: the first still, non-blank screen of the game ----
        if (self.opening is None and elapsed <= OPENING_WINDOW_S and self.static_steps >= MENU_STILL_STEPS
                and coarse.std() > BLANK_STD):
            self.opening = coarse
        if elapsed < OBSERVE_S and self.opening is None:    # first second: only watch
            self.stats['skip'] += 1
            return Action('skip')

        # ---- code layer 1: the start step ----
        action = self._start_step(coarse, elapsed, width, height)
        if action is not None:
            return action

        # ---- code layer 2: a dead screen for 8 s+ gets a different input, with back-off ----
        if still_s >= STILL_FORCE_S and elapsed >= self.next_force_at:
            options = self.controls.unstick_candidates(width, height)
            label, action = options[self.force_i % len(options)]
            self.force_i += 1
            self.forced_in_episode += 1
            self.next_force_at = elapsed + (FORCE_GAP_S if self.forced_in_episode < FORCE_BURST else FORCE_SLOW_GAP_S)
            self._record(f'{label} (chosen by code because the screen was frozen)')
            self.stats['force'] += 1
            return action

        # ---- the policy ----
        if self.model is None or self.processor is None:
            return self._heuristic(width, height)
        return self._gemma(frame, last, still_s, quiet_s, width, height)

    # ---- start step ----
    def _start_step(self, coarse, elapsed, width, height):
        near = self.opening is not None and frame_diff(coarse, self.opening) < MENU_DIFF
        if self.on_menu:      # stay while it looks like the opening screen and is not animating like play
            near = near and self.moving_steps < MENU_MOVING_STEPS
        else:                 # enter only on a still screen: moving gameplay that resembles the title is not a menu
            near = near and self.static_steps >= MENU_STILL_STEPS
        if not near:
            if self.on_menu:                                # we just left the menu: remember what did it
                self.worked = self.last_start
                spent = elapsed - self.menu_since
                if spent > QUICK_START_S:                   # quick, successful starts are free
                    self.menu_used_s += spent
            self.on_menu, self.menu_given_up = False, False
            return None
        if self.menu_given_up or self.menu_used_s >= MENU_BUDGET_S:
            return None
        if not self.on_menu:
            self.on_menu, self.menu_since, self.start_i = True, elapsed, 0
        if elapsed - self.menu_since > MENU_PATIENCE_S:     # probably gameplay that stands still: hand it to Gemma
            self.menu_used_s += elapsed - self.menu_since
            self.on_menu, self.menu_given_up = False, True
            return None
        if self.steps % START_EVERY:                        # let the game react to the last start input
            self.stats['skip'] += 1
            return Action('skip')
        candidates = self.controls.start_candidates(width, height)
        if self.worked is not None:
            candidates = [c for c in candidates if c[0] == self.worked] + candidates
        label, action = candidates[self.start_i % len(candidates)]
        self.start_i += 1
        self.last_start = label
        self._record(f'{label} (to start the game)')
        self.stats['start'] += 1
        return action

    # ---- heuristic policy (no model) ----
    def _heuristic(self, width, height):
        if self.heur_choice is None or self.steps % HEURISTIC_SWITCH == 0:
            options = self.controls.explore_candidates(width, height)
            self.heur_choice = options[self.rng.randrange(len(options))]
            self.stats['heuristic'] += 1
            label, action = self.heur_choice
            self._record(label)
            return action
        self.stats['skip'] += 1
        return Action('skip')                               # keep the held input running

    # ---- Gemma ----
    def _prompt_text(self, last, still_s, quiet_s=0.0):
        lines = [f'Brief: {self.description} Controls: {self.controls.text}']
        done = [(label, effect) for label, effect in self.history if effect is not None]
        if len(done) > 1:
            lines.append('Earlier actions: ' + '; '.join(f'{label} ({effect})' for label, effect in done[:-1][-(HISTORY - 1):]))
        if done:
            label, effect = done[-1]
            lines.append(f'Previous action: {label}. It {effect}.')
        else:
            lines.append('Previous action: nothing yet.')
        if last is not None and _get(last, 'ok', True) is False:
            reason = _get(last, 'error') or _get(last, 'reason') or 'no reason given'
            lines.append(f'Note: the game refused your previous action: {str(reason)[:160]}.')
        if still_s >= STILL_HINT_S:
            lines.append(f'Note: nothing on screen has changed for {still_s:.0f} s. If this is a menu, a dialog or a '
                         'game-over screen, press the key or click the button it shows; otherwise your inputs are '
                         'not working, so try a different one.')
        elif quiet_s >= QUIET_HINT_S:
            lines.append(f'Note: the screen has barely changed for {quiet_s:.0f} s. If this is a menu, a dialog or a '
                         'game-over screen, press the key or click the button it shows.')
        lines.append('Your action:')
        return '\n'.join(lines)

    def _ask_model(self, frame, text):
        import torch
        frame = frame.copy()
        frame.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        rules = RULES_HEAD + (RULES_MACRO if self.macros else '') + RULES_TAIL
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': rules}]},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]},
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True) + START
        inputs = self.processor(text=prompt, images=[frame], return_tensors='pt').to(self.model.device)
        with torch.inference_mode():
            reply = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                        prompt_lookup_num_tokens=20)
        return START + self.processor.decode(reply[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    def _parse(self, reply, width, height):
        """Gemma's reply -> (Action, is_macro). Anything unusable is `skip`."""
        choice = json.JSONDecoder().raw_decode(reply.strip())[0]
        tool = choice.get('tool')
        params = choice.get('params') or {}
        if tool not in MODEL_TOOLS or not isinstance(params, dict) or tool == 'skip':
            return Action('skip'), False
        if tool == 'press_key' and not isinstance(params.get('key'), str):
            return Action('skip'), False
        if tool == 'sequence' and not params.get('steps'):
            return Action('skip'), False
        params = to_pixels(params, width, height)
        if tool == 'clicks':
            x, y = params.get('x', (width - 1) // 2), params.get('y', (height - 1) // 2)
            try:
                n = min(max(int(float(params.get('n', 5))), 1), CLICKS_MAX)
            except (TypeError, ValueError):
                n = 5
            if not self.macros or n == 1:
                return Action('click', {'x': x, 'y': y}), False
            return click_burst(x, y, n), True
        return Action(tool, params), False

    def _gemma(self, frame, last, still_s, quiet_s, width, height):
        try:
            self.last_reply = self._ask_model(frame, self._prompt_text(last, still_s, quiet_s))
        except Exception:                                   # e.g. CUDA OOM on one frame: play on without Gemma
            self.stats['error'] += 1
            self.gemma_failures += 1
            if self.errors < ERROR_LOG_LIMIT:
                self.errors += 1
                print('[agent] Gemma error, heuristic used:\n' + traceback.format_exc(limit=2), flush=True)
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            if self.gemma_failures >= GEMMA_MAX_FAILURES:   # broken for good: stop paying for failed calls
                print('[agent] Gemma disabled after repeated failures; heuristic policy from now on.', flush=True)
                self.model = None
            return self._heuristic(width, height)
        self.gemma_failures = 0
        try:
            action, macro = self._parse(self.last_reply, width, height)
        except (ValueError, TypeError, KeyError, AttributeError):
            action, macro = Action('skip'), False
        if action.tool == 'skip':
            self.stats['skip'] += 1
        else:
            self._record(self.last_reply.strip()[:140], macro=macro)
            self.stats['macro' if macro else 'gemma'] += 1
        return action


print('Hidden-game agent v2 defined. Gemma loaded:', globals().get('model') is not None)
