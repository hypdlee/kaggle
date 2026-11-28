# ======================================================================================================
# Generalist Gaming Agent v2 — Motion-aware Planner/Actor around Qwen3.8-Flash-Next
# ======================================================================================================
import contextlib, dataclasses, hashlib, io, re, threading, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from gga.protocol import Action

try:
    from gga.protocol import NAMED_KEYS as _NAMED_KEYS
    NAMED_KEYS = {str(k) for k in _NAMED_KEYS}
except Exception:
    NAMED_KEYS = set()
NAMED_LOWER = {k.lower(): k for k in NAMED_KEYS}


def T(key):
    return MANAGER.timing[key]

# ---- Genre Speedrun Classifier & Shortcut Extractor (t=0, cached in static prefix) ---------------------
_GENRE_RULES = [
    ("tower_defense", ("tower defense", "turret", "towers", "creep", "creeps", "wave", "send next")),
    ("incremental", ("incremental", "idle", "gather", "light fire", "village", "beggar", "shop items", "producer", "clicker")),
    ("grid_puzzle", ("4x4", "slide", "merge", "tiles", "black hole", "pushing the squares", "sokoban")),
    ("card_puzzle", ("solitaire", "klondike", "foundations", "ace to king", "suit", "stock to draw", "cards")),
    ("rhythm", ("rhythm", "note", "lanes", "song", "music", "beat")),
    ("racing", ("racing", "race", "lap", "laps", "throttle", "brake", "steer", "track", "green line")),
    ("physics_drag", ("mini golf", "golf", "hole", "billiard", "pool", "drag from the ball", "slingshot")),
    ("shooter_action", ("shoot", "shooter", "shoot-'em-up", "enemies", "bullet", "bullets", "roguelite", "platformer", "arena", "autofire")),
]

_SPEEDRUN_TACTICS = {
    "tower_defense": "SPEEDRUN PRIOR (Tower Defense): Start immediately (pick map/Play). Place cheapest tower at the first sharp path bend/chokepoint first, upgrade chokepoint towers before spamming weak ones, and press wave-send / fast-forward keys right away to maximize income.",
    "incremental": "SPEEDRUN PRIOR (Incremental/Idle): Never sit idle. Rapid-click main production buttons (clicks X Y 25), immediately buy any newly highlighted/affordable upgrade or job, and switch newly unlocked tabs.",
    "grid_puzzle": "SPEEDRUN PRIOR (Grid/Sliding Puzzle): For 2048/sliding merges, lock the highest tile in one corner by strongly favoring two orthogonal arrows (e.g. grid_cycle ArrowUp ArrowLeft) and only reversing when locked. Never repeat 0%-change moves.",
    "card_puzzle": "SPEEDRUN PRIOR (Card/Solitaire): Prioritize moving Aces/low cards up to the top foundation slots, uncover face-down columns, draw from stock systematically, and avoid A<->B ping-pong drags.",
    "rhythm": "SPEEDRUN PRIOR (Rhythm): Click once early to enable audio, select song/PLAY fast, then tap named lane keys rapidly in rhythm with incoming notes.",
    "racing": "SPEEDRUN PRIOR (Racing): Hold accelerate nearly 100%, use short crisp steering taps/holds (150-300ms), and recover immediately if Motion vel stalls against a wall.",
    "physics_drag": "SPEEDRUN PRIOR (Physics/Golf): Drag cleanly from the ball along the exact aim vector specified by controls; adjust angle/power based on where the ball stopped.",
    "shooter_action": "SPEEDRUN PRIOR (Shooter/Action): NEVER stand still! Circle-strafe continuously (strafe_fire or hold move+fire) while aiming ahead of Motion/Targets toward enemies, toggle autofire if available, and push toward exits/pickups.",
    "general": "SPEEDRUN PRIOR (General): Escape menus fast, maximize score-producing actions per second, explore new areas/buttons if score stalls, and never repeat dead inputs.",
}


def _classify_speedrun(info):
    desc = (info.get("description") or "").lower()
    ctrl = (info.get("controls") or "").lower()
    blob = desc + " " + ctrl
    best_genre, best_hits = "general", 0
    for genre, kws in _GENRE_RULES:
        hits = sum(1 for kw in kws if kw in blob)
        if hits > best_hits:
            best_genre, best_hits = genre, hits
    hints = []
    m_auto = re.search(r"\b([a-z0-9])\s+toggles?\s+autofire", ctrl)
    if m_auto:
        hints.append(f"press '{m_auto.group(1)}' early to toggle autofire")
    m_ff = re.search(r"([=a-z0-9])\s+toggles?\s+fast[- ]?forward", ctrl)
    if m_ff:
        hints.append(f"press '{m_ff.group(1)}' for fast-forward")
    if "enter sends" in ctrl or "enter to send" in ctrl:
        hints.append("tap Enter to send next wave early")
    if "send next" in ctrl:
        hints.append("click 'Send Next' to rush waves")
    if "skip" in ctrl and "do not count" in ctrl:
        hints.append("AVOID skip gesture (skipped levels score 0)")
    tactic = _SPEEDRUN_TACTICS[best_genre]
    if hints:
        tactic += " Shortcuts: " + "; ".join(hints) + "."
    return best_genre, tactic


def _salient_targets(img_rgb, max_k=3):
    # Fast <0.5 ms rare-colour foreground target finder in 0-999 coordinates.
    arr = np.asarray(img_rgb.resize((48, 30), Image.NEAREST), dtype=np.uint8)
    q = (arr >> 5)
    buckets = (q[..., 0].astype(np.int32) << 6) | (q[..., 1].astype(np.int32) << 3) | q[..., 2].astype(np.int32)
    counts = np.bincount(buckets.ravel(), minlength=512)
    bg = int(counts.argmax())
    rare = (buckets != bg) & (counts[buckets] <= 45)
    ys, xs = np.where(rare)
    if len(xs) == 0:
        return []
    # Cluster into 4x4 coarse cells and return top-k non-border clusters
    grid = {}
    for y, x in zip(ys.tolist(), xs.tolist()):
        if y <= 2:  # ignore top HUD bar
            continue
        key = (x // 6, y // 5)
        cx = int(round(x * 999.0 / 47.0))
        cy = int(round(y * 999.0 / 29.0))
        cnt, sx, sy = grid.get(key, (0, 0, 0))
        grid[key] = (cnt + 1, sx + cx, sy + cy)
    ranked = sorted(grid.values(), reverse=True)[:max_k]
    return [(sx // cnt, sy // cnt) for cnt, sx, sy in ranked if cnt >= 2]



TRAIL_HOLD_MS = 1600        # trailing open-ended hold duration before auto-release
MAX_PROGRAM_MS = 5000
IMG_SIDE = 1024              # Actor image long side (sharp small buttons/text, low prefill cost)
COACH_IMG_SIDE = 1024       # Async Coach image long side
FROZEN_EPS = 0.004          # mean |diff| (0..1) under which the screen counts as unchanged
BIG_CHANGE = 0.35           # high raw pixel jump -> scene change fallback
SCENE_DIST_CHANGE = 0.30    # scroll-invariant 64-bin colour histogram distance -> scene change
UNSTICK_AFTER = 6           # frozen replies before safe scripted probes are interleaved
GRID_OVERLAY = True         # faint 0-999 axis grid drawn on screenshots
COACH_STALE_S = 12.0        # coach replies older than this game time are dropped

COMMANDS = '''Commands (coordinates are on a 0-999 grid over the screenshot: x 0=left..999=right, y 0=top..999=bottom; the faint magenta lines and labels mark every 100 units; MS = milliseconds):
  click X Y               left click
  rclick X Y              right click
  clicks X Y N            N fast left clicks on one spot (N up to 40, about 16 per second)
  move X Y [MS]           move the pointer there (hover / aim), then wait MS
  drag X1 Y1 X2 Y2        press at X1 Y1, drag to X2 Y2, release
  tap KEY [N]             press KEY once (or N times)
  hold KEYS [MS]          hold keys together for MS, join keys with + (example: hold ArrowRight+Space 400)
  hold KEYS+Mouse X Y [MS]  also hold the left mouse button with the pointer at X Y (aim and fire)
  wait MS                 do nothing
  type TEXT               type letters
  aim_motion KEYS [MS]    aim & fire at CPU-tracked moving target + hold KEYS (e.g. aim_motion w+a 500)
  strafe_fire K1 K2 [MS]  circle-strafe K1 then K2 while firing at target (e.g. strafe_fire a w 600)
  grid_cycle K1 K2        fast sliding-puzzle corner burst: tap K1; tap K2; tap K1
Keys: single characters (w a s d r 1 2 ...) or ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift Tab Backspace.
Chain commands with ";" to make a short program that runs in order, e.g.
  hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight
  clicks 480 520 15; click 850 200
  hold w+Mouse 610 340 600; hold d+Mouse 650 330
A hold without MS at the end lasts until your next reply. Your next reply comes about 0.3-0.5 seconds later and replaces whatever is still running, so put the most urgent input first and plan about 1 second of input.'''

SYSTEM_ACT = f'''You are an expert video-game player controlling a real-time browser game from screenshots. The game keeps running while you think, so act decisively and keep inputs going. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

How to play well:
- Follow the brief, the controls, and the NOTES from your coach.
- If a title, menu, pause, level-complete or game-over screen shows, get back into play: click its button (Play, Start, Retry, Continue, OK, Next) or press the key it names (often Enter or Space).
- Click exactly on the centre of the buttons and targets you see.
- Use Motion telemetry (when shown) to track and lead moving objects or avoid oncoming hazards.
- If recent inputs caused no visible change, do something different.
- The magenta grid lines and cyan cursor crosshair (when shown) are visual aids, not part of the game.
Reply with ONE line of commands and nothing else.'''

SYSTEM_PLAN = f'''You are an expert video-game player and coach for a real-time browser game you have never seen. You get screenshots from the last seconds (oldest first, the last one is NOW), the brief, your previous notes, and a log of recent inputs with how much the screen changed after each. Work out how this game is played and how to score more, then give the next inputs. The score counts in-game progress (points, money, levels, distance, ...); doing nothing scores 0.

{COMMANDS}

Tactics by kind of game:
- Clicker / idle / tycoon / management: click the main money source fast (clicks), buy upgrades and producers whenever affordable, keep buying.
- Platformer / runner: move toward the goal (usually right), jump over gaps, hazards and enemies, collect items.
- Shooter / arena / space: keep moving, aim ahead of moving enemies and fire continuously, dodge bullets.
- Puzzle / board / match / line-drawing: understand the rule, make deliberate moves that make progress, never repeat moves that did nothing.
- Racing / driving: hold accelerate, steer to stay on the track.
- Roguelike / adventure / exploration: explore, fight, pick up items, take exits or stairs to progress, avoid dying.
- Sports / physics / rhythm / typing: time inputs to what the screen shows.
- Title / menu / game-over screens: click Play/Start/Retry or press the key shown (Enter, Space).

Reflect like a coach reviewing a replay: if the score stopped rising, a life was lost or the game ended, explain why in LEARNED and switch tactics in PLAN; keep confirmed controls and mechanics in RULES. Ignore the magenta grid lines, they are not part of the game.

Reply in exactly this format, one short line each:
SCREEN: what is on screen now
SCORE: the score, money or level shown, or ?
RULES: confirmed controls, scoring rules, and key UI button coordinates (cumulative)
LEARNED: what recent inputs did or failed to do, hazards, and stalls
PLAN: the best concrete tactic for the next 20 seconds (where to click, which keys, what to avoid)
ACT: one line of commands to run now'''

# ---- key normalisation -------------------------------------------------------------------------------
_ALIAS = {
    'space': 'Space', 'spacebar': 'Space', 'enter': 'Enter', 'return': 'Enter', 'esc': 'Escape',
    'escape': 'Escape', 'tab': 'Tab', 'shift': 'Shift', 'shiftleft': 'Shift', 'lshift': 'Shift',
    'ctrl': 'Control', 'control': 'Control', 'controlleft': 'Control', 'alt': 'Alt', 'backspace': 'Backspace',
    'delete': 'Delete', 'del': 'Delete', 'up': 'ArrowUp', 'arrowup': 'ArrowUp', 'uparrow': 'ArrowUp',
    'down': 'ArrowDown', 'arrowdown': 'ArrowDown', 'downarrow': 'ArrowDown', 'left': 'ArrowLeft',
    'arrowleft': 'ArrowLeft', 'leftarrow': 'ArrowLeft', 'right': 'ArrowRight', 'arrowright': 'ArrowRight',
    'rightarrow': 'ArrowRight', 'pageup': 'PageUp', 'pagedown': 'PageDown', 'home': 'Home', 'end': 'End',
    'insert': 'Insert', '↑': 'ArrowUp', '↓': 'ArrowDown', '←': 'ArrowLeft', '→': 'ArrowRight',
}
_LMB = {'mouse', 'lmb', 'mouseleft', 'leftmouse', 'leftclick', 'mouse1', 'leftbutton', 'lclick'}
_RMB = {'rmb', 'mouseright', 'rightmouse', 'rightclick', 'mouse2', 'rightbutton'}
_NUM = re.compile(r'^-?\d+(?:\.\d+)?$')


def norm_key(tok):
    t = tok.strip().strip('"\'`.,:[]{}()')
    if not t:
        return None
    low = t.lower()
    if low in _ALIAS:
        k = _ALIAS[low]
    elif len(t) == 1:
        k = low if t.isalpha() else t
    elif low in NAMED_LOWER:
        k = NAMED_LOWER[low]
    elif re.fullmatch(r'f\d{1,2}', low):
        k = low.upper()
    elif re.fullmatch(r'key[a-z]', low):
        k = low[3]
    elif re.fullmatch(r'digit\d', low):
        k = low[5]
    else:
        return None
    if NAMED_KEYS and len(k) > 1 and k not in NAMED_KEYS:
        return NAMED_LOWER.get(k.lower())
    return k


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---- command language: parse -> ops -----------------------------------------------------------------
_VERBS = {'click', 'lclick', 'rclick', 'rightclick', 'dblclick', 'doubleclick', 'clicks', 'move', 'hover', 'aim',
          'drag', 'swipe', 'tap', 'press', 'key', 'hold', 'keys', 'wait', 'sleep', 'idle', 'type', 'skip', 'noop', 'aim_motion', 'strafe_fire', 'grid_cycle'}


def _pick_line(text):
    text = text.replace('`', ' ').replace('*', ' ')
    m = re.search(r'ACT\s*:\s*([^\n]*)', text)
    if m and m.group(1).strip():
        return m.group(1)
    for line in text.splitlines():
        words = line.replace(';', ' ').split()
        if words and words[0].lower().rstrip(':') in _VERBS:
            return line
    return text.splitlines()[0] if text.strip() else ''


def parse_program(text):
    ops = []
    for part in re.split(r'[;|]', _pick_line(text)):
        toks = re.sub(r'[,()=]', ' ', part).split()
        if not toks:
            continue
        verb = toks[0].lower().rstrip(':')
        args = toks[1:]
        nums = [float(a) for a in args if _NUM.match(a)]
        words = [a for a in args if not _NUM.match(a)]
        xy = lambda i=0: (_clamp(int(nums[i]), 0, 999), _clamp(int(nums[i + 1]), 0, 999))
        try:
            if verb in ('click', 'lclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'left'})
            elif verb in ('rclick', 'rightclick') and len(nums) >= 2:
                ops.append({'op': 'click', 'xy': xy(), 'b': 'right'})
            elif verb in ('dblclick', 'doubleclick') and len(nums) >= 2:
                ops.append({'op': 'clicks', 'xy': xy(), 'n': 2})
            elif verb == 'clicks' and len(nums) >= 2:
                n = int(nums[2]) if len(nums) >= 3 else 10
                ops.append({'op': 'clicks', 'xy': xy(), 'n': _clamp(n, 1, 40)})
            elif verb in ('move', 'hover', 'aim') and len(nums) >= 2:
                ms = int(nums[2]) if len(nums) >= 3 else 0
                ops.append({'op': 'move', 'xy': xy(), 'ms': _clamp(ms, 0, 3000)})
            elif verb in ('drag', 'swipe') and len(nums) >= 4:
                ops.append({'op': 'drag', 'xy': xy(0), 'xy2': xy(2)})
            elif verb in ('tap', 'press', 'key') and words:
                keys = [norm_key(k) for w in words for k in w.split('+')]
                keys = [k for k in keys if k]
                n = _clamp(int(nums[0]), 1, 20) if nums else 1
                if len(keys) == 1:
                    ops.append({'op': 'tap', 'key': keys[0], 'n': n})
                elif keys:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': [], 'xy': None, 'ms': 120})
            elif verb in ('hold', 'keys') or (verb not in _VERBS and norm_key(toks[0]) and len(toks[0]) > 1):
                if verb not in ('hold', 'keys'):
                    words = [toks[0]] + words
                keys, buttons = [], []
                for w in words:
                    for k in w.split('+'):
                        lk = k.lower().strip()
                        if lk in _LMB:
                            buttons.append('left')
                        elif lk in _RMB:
                            buttons.append('right')
                        else:
                            nk = norm_key(k)
                            if nk and nk not in keys:
                                keys.append(nk)
                pos, ms = None, None
                if len(nums) >= 3:
                    pos, ms = xy(), int(nums[2])
                elif len(nums) == 2:
                    pos = xy()
                elif len(nums) == 1:
                    ms = int(nums[0])
                if keys or buttons:
                    ops.append({'op': 'hold', 'keys': keys, 'buttons': sorted(set(buttons)), 'xy': pos,
                                'ms': None if ms is None else _clamp(ms, 0, 3000)})
            elif verb in ('wait', 'sleep', 'idle'):
                ops.append({'op': 'wait', 'ms': _clamp(int(nums[0]) if nums else 300, 0, 3000)})
            elif verb == 'type':
                txt = part.split(None, 1)[1].strip().strip('"\'') if len(part.split(None, 1)) > 1 else ''
                if txt:
                    ops.append({'op': 'type', 'text': txt[:30]})
            elif verb == 'aim_motion':
                keys = [norm_key(k) for w in words for k in w.split('+') if norm_key(k)]
                ms = _clamp(int(nums[0]), 120, 2000) if nums else 500
                ops.append({'op': 'aim_motion', 'keys': keys, 'ms': ms})
            elif verb == 'strafe_fire' and len(words) >= 2:
                k1 = [norm_key(k) for k in words[0].split('+') if norm_key(k)]
                k2 = [norm_key(k) for k in words[1].split('+') if norm_key(k)]
                ms = _clamp(int(nums[0]), 200, 2000) if nums else 600
                if k1 or k2:
                    ops.append({'op': 'strafe_fire', 'k1': k1, 'k2': k2, 'ms': ms})
            elif verb == 'grid_cycle' and len(words) >= 2:
                k1, k2 = norm_key(words[0]), norm_key(words[1])
                if k1 and k2:
                    ops.append({'op': 'tap', 'key': k1, 'n': 1})
                    ops.append({'op': 'tap', 'key': k2, 'n': 1})
                    ops.append({'op': 'tap', 'key': k1, 'n': 1})
            elif verb in ('skip', 'noop'):
                ops.append({'op': 'wait', 'ms': 300})
        except (ValueError, IndexError):
            continue
        if len(ops) >= 12:
            break
    return ops


def fmt_program(ops):
    out = []
    for o in ops:
        k = o['op']
        if k == 'click':
            out.append(f"{'click' if o['b'] == 'left' else 'rclick'} {o['xy'][0]} {o['xy'][1]}")
        elif k == 'clicks':
            out.append(f"clicks {o['xy'][0]} {o['xy'][1]} {o['n']}")
        elif k == 'move':
            out.append(f"move {o['xy'][0]} {o['xy'][1]}" + (f" {o['ms']}" if o['ms'] else ''))
        elif k == 'drag':
            out.append(f"drag {o['xy'][0]} {o['xy'][1]} {o['xy2'][0]} {o['xy2'][1]}")
        elif k == 'tap':
            out.append(f"tap {o['key']}" + (f" {o['n']}" if o['n'] > 1 else ''))
        elif k == 'hold':
            ks = '+'.join(o['keys'] + (['Mouse'] if 'left' in o['buttons'] else []))
            s = f"hold {ks}"
            if o['xy']:
                s += f" {o['xy'][0]} {o['xy'][1]}"
            if o['ms'] is not None:
                s += f" {o['ms']}"
            out.append(s)
        elif k == 'wait':
            out.append(f"wait {o['ms']}")
        elif k == 'type':
            out.append(f"type {o['text']}")
        elif k == 'aim_motion':
            out.append(f"aim_motion {'+'.join(o['keys']) or 'none'} {o['ms']}")
        elif k == 'strafe_fire':
            out.append(f"strafe_fire {'+'.join(o['k1']) or 'none'} {'+'.join(o['k2']) or 'none'} {o['ms']}")
    return '; '.join(out)


# ---- tool schemas --------------------------------------------------------------------------------------
def _as_dict(t):
    if isinstance(t, dict):
        return t
    if hasattr(t, 'model_dump'):
        return t.model_dump()
    if dataclasses.is_dataclass(t):
        return dataclasses.asdict(t)
    return dict(getattr(t, '__dict__', {}))


class ToolTable:
    def __init__(self, tools):
        self.schemas = {}
        for t in tools or []:
            d = _as_dict(t)
            name = d.get('name') or getattr(t, 'name', None)
            schema = d.get('parameters') or d.get('input_schema') or d.get('schema') or d.get('params') or {}
            if name:
                self.schemas[str(name)] = schema if isinstance(schema, dict) else {}
        self.has = lambda n: (not self.schemas) or n in self.schemas
        seq = self.schemas.get('sequence', {})
        steps = (seq.get('properties') or {}).get('steps') or {}
        items = steps.get('items') or {}
        self.step_fields = set((items.get('properties') or {}).keys())
        self.max_steps = int(steps.get('maxItems') or 200)
        dur = (items.get('properties') or {}).get('duration_ms') or {}
        self.max_dur = int(dur.get('maximum') or 10000)

    def props(self, name):
        return set(((self.schemas.get(name) or {}).get('properties') or {}).keys())


# ---- compile ops -> Action -----------------------------------------------------------------------------
class Compiler:
    def __init__(self, W, H, table, pointer):
        self.W, self.H, self.t = W, H, table
        self.px, self.py = pointer if pointer else (W // 2, H // 2)
        self.seq_duration_ms = 0
        self.is_atomic_burst = False

    def pix(self, xy):
        return (int(round(xy[0] * (self.W - 1) / 999)), int(round(xy[1] * (self.H - 1) / 999)))

    def single(self, o):
        t = self.t
        if o['op'] == 'click' and t.has('click'):
            x, y = self.pix(o['xy'])
            p = {'x': x, 'y': y}
            if o['b'] != 'left':
                if 'button' not in t.props('click'):
                    return None
                p['button'] = o['b']
            self.px, self.py = x, y
            return Action('click', p)
        if o['op'] == 'tap' and o['n'] == 1 and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'move' and not o['ms'] and t.has('move'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('move', {'x': x, 'y': y})
        if o['op'] == 'drag' and t.has('drag'):
            props = t.props('drag')
            (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
            if {'x1', 'y1', 'x2', 'y2'} <= props:
                self.px, self.py = x2, y2
                return Action('drag', {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
        return None

    def sequence(self, ops):
        steps, total = [], 0
        cap = max(4, self.t.max_steps) - 1

        def add(keys, buttons, ms, pos=None):
            nonlocal total
            if len(steps) >= cap:
                return
            if pos is not None:
                self.px, self.py = pos
            ms = int(_clamp(ms, 0, self.t.max_dur))
            steps.append({'keys': list(keys), 'buttons': list(buttons), 'x': self.px, 'y': self.py,
                          'duration_ms': ms})
            total += ms

        for i, o in enumerate(ops):
            if total >= MAX_PROGRAM_MS or len(steps) >= cap:
                break
            last = i == len(ops) - 1
            k = o['op']
            if k == 'click':
                add([], [], 20, self.pix(o['xy'])); add([], [o['b']], 50); add([], [], 40)
            elif k == 'clicks':
                add([], [], 20, self.pix(o['xy']))
                for _ in range(o['n']):
                    add([], ['left'], 30); add([], [], 30)
            elif k == 'move':
                add([], [], max(40, o['ms']), self.pix(o['xy']))
            elif k == 'drag':
                (x1, y1), (x2, y2) = self.pix(o['xy']), self.pix(o['xy2'])
                add([], [], 30, (x1, y1)); add([], ['left'], 60, (x1, y1))
                for j in range(1, 7):
                    add([], ['left'], 30, (x1 + (x2 - x1) * j // 6, y1 + (y2 - y1) * j // 6))
                add([], ['left'], 60, (x2, y2)); add([], [], 30)
            elif k == 'tap':
                for _ in range(o['n']):
                    add([o['key']], [], 70); add([], [], 40)
            elif k == 'hold':
                ms = o['ms'] if o['ms'] is not None else (TRAIL_HOLD_MS if last else 300)
                add(o['keys'], o['buttons'], ms, self.pix(o['xy']) if o['xy'] else None)
            elif k == 'wait':
                add([], [], o['ms'])
            elif k == 'type':
                for ch in o['text']:
                    key = 'Space' if ch == ' ' else (ch.lower() if ch.isalpha() else ch)
                    add([key], [], 50); add([], [], 30)
        steps.append({'keys': [], 'buttons': [], 'x': self.px, 'y': self.py, 'duration_ms': 0})
        if self.t.step_fields:
            steps = [{k: v for k, v in s.items() if k in self.t.step_fields} for s in steps]
        self.seq_duration_ms = total
        # Protect atomic bursts (clicks/drag/type) that don't end in an open-ended hold
        last_op = ops[-1]
        ends_open_hold = (last_op['op'] == 'hold' and last_op['ms'] is None)
        has_burst = any(o['op'] == 'clicks' and o['n'] >= 4 for o in ops) or any(
            o['op'] in ('drag', 'type') for o in ops
        )
        self.is_atomic_burst = has_burst and not ends_open_hold
        return Action('sequence', {'steps': steps})

    def fallback(self, o):
        a = self.single(o)
        if a is not None:
            return a
        t = self.t
        if o['op'] in ('click', 'clicks') and t.has('click'):
            x, y = self.pix(o['xy'])
            self.px, self.py = x, y
            return Action('click', {'x': x, 'y': y})
        if o['op'] == 'tap' and t.has('press_key'):
            return Action('press_key', {'key': o['key']})
        if o['op'] == 'hold' and o['keys']:
            props = t.props('hold_keys')
            if 'hold_keys' in t.schemas and 'keys' in props:
                p = {'keys': o['keys']}
                for name in ('duration_ms', 'ms', 'duration'):
                    if name in props:
                        p[name] = o['ms'] if o['ms'] is not None else TRAIL_HOLD_MS
                return Action('hold_keys', p)
            if t.has('press_key'):
                return Action('press_key', {'key': o['keys'][0]})
        if o['op'] == 'hold' and o['xy'] and t.has('click'):
            x, y = self.pix(o['xy'])
            return Action('click', {'x': x, 'y': y})
        return Action('skip')

    def compile(self, ops, use_sequence):
        if not ops:
            return Action('skip')
        if len(ops) == 1:
            a = self.single(ops[0])
            if a is not None:
                return a
        if use_sequence and self.t.has('sequence'):
            return self.sequence(ops)
        return self.fallback(ops[0])


# ---- perception scaffolds ------------------------------------------------------------------------------
def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def grid_overlay(img, pointer=None, W=1600, H=1000):
    # Faint 0-999 coordinate grid with non-occluding shadow-outlined edge labels + live cyan cursor crosshair.
    im = img.convert('RGBA')
    w, h = im.size
    layer = Image.new('RGBA', im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fs = max(10, min(w, h) // 48)
    font = _font(fs)
    for v in range(100, 1000, 100):
        x = round(v * (w - 1) / 999)
        y = round(v * (h - 1) / 999)
        d.line([(x, 0), (x, h)], fill=(255, 0, 255, 42), width=1)
        d.line([(0, y), (w, y)], fill=(255, 0, 255, 42), width=1)
        for (tx, ty) in ((x + 2, 1), (2, y + 1)):
            d.text((tx + 1, ty + 1), str(v), fill=(0, 0, 0, 175), font=font)
            d.text((tx, ty), str(v), fill=(255, 255, 255, 205), font=font)
    if pointer is not None and W > 0 and H > 0:
        px = round(_clamp(pointer[0], 0, W - 1) * (w - 1) / max(1, W - 1))
        py = round(_clamp(pointer[1], 0, H - 1) * (h - 1) / max(1, H - 1))
        r = max(5, min(w, h) // 70)
        d.ellipse([px - r, py - r, px + r, py + r], outline=(0, 255, 255, 215), width=2)
        d.line([(px - r - 4, py), (px + r + 4, py)], fill=(0, 255, 255, 215), width=1)
        d.line([(px, py - r - 4), (px, py + r + 4)], fill=(0, 255, 255, 215), width=1)
    return Image.alpha_composite(im, layer).convert('RGB')


# ---- pixels & telemetry --------------------------------------------------------------------------------
def _small(img):
    return np.asarray(img.convert('L').resize((96, 54), Image.BILINEAR), dtype=np.float32) / 255.0


def _screen_key(small):
    q = (small[::4, ::4] * 15).astype(np.uint8)   # 24x14 x 16 levels: avoids puzzle-state collisions
    return hashlib.md5(q.tobytes()).hexdigest()[:12]


def _color_sig(img):
    arr = np.asarray(img.resize((96, 60), Image.NEAREST), dtype=np.uint8) >> 6
    bins = (arr[..., 0].astype(np.int32) << 4) | (arr[..., 1].astype(np.int32) << 2) | arr[..., 2].astype(np.int32)
    hist = np.bincount(bins.ravel(), minlength=64).astype(np.float32)
    return hist / max(1.0, float(hist.sum()))


def _sig_dist(a, b):
    if a is None or b is None:
        return 0.0
    return 0.5 * float(np.abs(a - b).sum())


def _motion_info(prev_small, small, prev_xy):
    # Fast CPU motion centroid + clamped velocity in 0-999 coordinates (<0.5 ms).
    if prev_small is None:
        return None, ''
    diff = np.abs(small - prev_small)
    mask = diff > 0.055
    count = int(mask.sum())
    area_pct = 100.0 * count / float(diff.size)
    if area_pct < 0.3 or area_pct > 30.0:
        return None, ''
    ys, xs = np.where(mask)
    h, w = small.shape
    cx = _clamp(int(round(float(xs.mean()) * 999.0 / max(w - 1, 1))), 0, 999)
    cy = _clamp(int(round(float(ys.mean()) * 999.0 / max(h - 1, 1))), 0, 999)
    vel = ''
    if prev_xy is not None:
        dx = _clamp(cx - prev_xy[0], -60, 60)
        dy = _clamp(cy - prev_xy[1], -60, 60)
        if abs(dx) >= 8 or abs(dy) >= 8:
            vel = f' vel=({dx:+d},{dy:+d})'
    return (cx, cy), f'Motion: active_center=({cx},{cy}) area={area_pct:.1f}%{vel}'


def _jpeg_of(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, (tuple, list)):
        for v in item:
            if isinstance(v, (bytes, bytearray)):
                return bytes(v)
    for name in ('image', 'jpeg', 'data'):
        v = getattr(item, name, None)
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def _refusal(last):
    if last is None:
        return ''
    d = last if isinstance(last, dict) else _as_dict(last)
    if not d:
        s = str(last)
        return s[:160] if re.search(r'refus|invalid|error', s, re.I) else ''
    ok = d.get('ok', True)
    err = d.get('error') or d.get('reason') or ''
    if ok is False or err:
        return str(err or 'refused')[:160]
    return ''


def _parse_num_score(text):
    if not text or text.strip() == '?':
        return None
    m = re.search(r'(-?\d[\d,]*(?:\.\d+)?)\s*([kKmMbB]?)', text.strip())
    if not m:
        return None
    try:
        val = float(m.group(1).replace(',', ''))
    except ValueError:
        return None
    mult = {'k': 1e3, 'm': 1e6, 'b': 1e9}.get(m.group(2).lower(), 1.0)
    return val * mult


def _safe_unstick(controls=''):
    # Safe unstick probe list without destructive Restart ('r') or Pause ('Escape') keys.
    probes = ['click 500 500', 'tap Enter', 'tap Space', 'click 500 620', 'click 500 760',
              'click 500 380', 'click 250 720', 'click 750 720',
              'hold ArrowRight 600; tap ArrowUp', 'drag 500 650 500 350', 'click 500 880']
    low = (controls or '').lower()
    if 'wasd' in low:
        probes.insert(5, 'hold d 600; tap w')
    if re.search(r'\bz\b', low):
        probes.insert(3, 'tap z')
    if 'skip' in low and 'do not count' in low:
        probes = [p for p in probes if 'drag' not in p]
    return probes


def _merge_mem(prev, new_text, cap=320):
    new_text = (new_text or '').strip()
    if not new_text:
        return prev
    if not prev:
        return new_text[:cap]
    if new_text.lower() in prev.lower():
        return prev
    parts = [p.strip() for p in prev.split(' | ') if p.strip()]
    for seg in re.split(r'\s*[|;]\s*', new_text):
        seg = seg.strip()
        if seg and all(seg.lower() not in existing.lower() for existing in parts):
            parts.append(seg)
    merged = ' | '.join(parts)
    if len(merged) > cap:
        while len(parts) > 1 and len(' | '.join(parts)) > cap:
            parts.pop(0)
        merged = ' | '.join(parts)[-cap:]
    return merged


class BackgroundCoach:
    # Epoch-isolated async planner: stale game N requests never block game N+1.

    def __init__(self, manager_or_client):
        self.client = manager_or_client
        self.pool = ThreadPoolExecutor(max_workers=2)
        self._lock = threading.Lock()
        self.active_epoch = 0
        self.current_epoch = -1
        self.current_future = None

    def set_epoch(self, epoch):
        with self._lock:
            self.active_epoch = epoch

    def available(self, epoch):
        with self._lock:
            if self.current_epoch != epoch:
                return True
            return self.current_future is None or self.current_future.done()

    def start(self, epoch, asked_el, request):
        def _run():
            out = self.client.generate(*request, timeout=60)
            return (epoch, asked_el, out)

        with self._lock:
            self.active_epoch = epoch
            self.current_epoch = epoch
            self.current_future = self.pool.submit(_run)
            return self.current_future


BACKGROUND_COACH = BackgroundCoach(MANAGER)


class QwenAgent:
    def __init__(self):
        self.last_elapsed = float('inf')
        self.table, self._tools_id = ToolTable([]), None
        self.epoch = 0
        self._new_game()

    def reset_game(self):
        self._new_game()

    def _new_game(self):
        self.epoch += 1
        BACKGROUND_COACH.set_epoch(self.epoch)
        self.steps = 0
        self.notes = ''
        self.rules_mem = ''
        self.learned_mem = ''
        self.coach_act = ''
        self.plan_t = None
        self.plan_sig = None
        self.pending_plan = None
        self.log = deque(maxlen=8)
        self.frames = deque(maxlen=48)
        self.prev_small = None
        self.prev_sig = None
        self.prev_motion_xy = None
        self.motion_vel = (0, 0)
        self.motion_text = ''
        self.salient_xy = []
        self.speedrun_genre = ''
        self.speedrun_tactic = ''
        self.frozen = 0
        self.scores = deque(maxlen=6)
        self.num_scores = deque(maxlen=6)   # (elapsed_s, float_val)
        self.pointer = None
        self.use_sequence = True
        self.seq_refusals = 0
        self.seq_busy_until = 0.0
        self.last_tool = None
        self.noop_counts = {}               # screen_key -> {cmd: fail_count}
        self.unstick_probes = _safe_unstick('')
        self.unstick_i = 0
        self.last_action = 'none'
        self.thought_s = 0.0
        self.mode = ''

    def sync_pointer(self, px, py):
        if px is not None and py is not None:
            self.pointer = (int(px), int(py))

    def record_external_action(self, el, cmd):
        self.log.append({'t': float(el or 0.0), 'cmd': str(cmd)[:90], 'change': None, 'key': None})

    def _prepare_frame(self, obs, info):
        frame = Image.open(io.BytesIO(obs.image)).convert('RGB')
        W = int(info.get('width') or frame.size[0])
        H = int(info.get('height') or frame.size[1])
        small = _small(frame)
        sig = _color_sig(frame)
        delta = 1.0 if self.prev_small is None else float(np.abs(small - self.prev_small).mean())
        sig_dist = _sig_dist(sig, self.prev_sig)
        motion = 0.0
        recent = list(getattr(obs, 'frames', None) or [])
        if len(recent) >= 2:
            a, b = _jpeg_of(recent[0]), _jpeg_of(recent[-1])
            if a and b:
                motion = float(np.abs(_small(Image.open(io.BytesIO(b))) - _small(Image.open(io.BytesIO(a)))).mean())
        active = max(delta, motion) if self.prev_small is not None else 1.0
        if mxy := _motion_info(self.prev_small, small, self.prev_motion_xy):
            pt, mtxt = mxy
            if pt is not None and self.prev_motion_xy is not None:
                self.motion_vel = (_clamp(pt[0] - self.prev_motion_xy[0], -60, 60), _clamp(pt[1] - self.prev_motion_xy[1], -60, 60))
            elif pt is None:
                self.motion_vel = (0, 0)
            self.prev_motion_xy, self.motion_text = pt, mtxt
        self.salient_xy = _salient_targets(frame)
        if self.log and self.log[-1]['change'] is None:
            self.log[-1]['change'] = delta
            if active < FROZEN_EPS and self.log[-1]['key']:
                d = self.noop_counts.setdefault(self.log[-1]['key'], {})
                c = self.log[-1]['cmd']
                d[c] = d.get(c, 0) + 1
        self.prev_small, self.prev_sig = small, sig
        self.frozen = self.frozen + 1 if active < FROZEN_EPS else 0
        skey = _screen_key(small)
        img_act = frame.copy()
        img_act.thumbnail((IMG_SIDE, IMG_SIDE))
        img_coach = frame.copy()
        img_coach.thumbnail((COACH_IMG_SIDE, COACH_IMG_SIDE))
        if GRID_OVERLAY:
            img_act = grid_overlay(img_act, pointer=self.pointer, W=W, H=H)
            img_coach = grid_overlay(img_coach)
        return W, H, delta, sig, sig_dist, skey, img_act, img_coach

    def observe_passive(self, obs, info=None):
        # Called during StartStepAgent menu clicks to record frames and warm-start BackgroundCoach at t=0.
        info = info if info is not None else (getattr(obs, 'info', None) or {})
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        self.last_elapsed = el
        if self.steps == 0:
            self.unstick_probes = _safe_unstick(info.get('controls', ''))
            self.speedrun_genre, self.speedrun_tactic = _classify_speedrun(info)
        _, _, _, sig, _, _, _, img_coach = self._prepare_frame(obs, info)
        self.frames.append((el, img_coach))
        if self.plan_sig is None:
            self.plan_sig = sig
        self.steps += 1
        if MANAGER.ready() and self.pending_plan is None and self.plan_t is None and BACKGROUND_COACH.available(self.epoch):
            self.pending_plan = BACKGROUND_COACH.start(self.epoch, el, self._plan_request(info, el, ''))
            self.plan_t = el
            self.plan_sig = sig

    def step(self, obs, tools):
        t0 = time.time()
        pad = T('ACT_SECONDS')
        try:
            action, pad = self._step(obs, tools)
        except Exception as e:
            print('agent error:', repr(e)[:300])
            action = Action('skip')
        self.thought_s = time.time() - t0
        time.sleep(max(0.0, pad - self.thought_s))
        return action

    def _step(self, obs, tools):
        el = float(getattr(obs, 'elapsed_s', 0.0) or 0.0)
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (getattr(obs, 'last_action', None) or {}).get('dropped', []))
        if restarted or el < self.last_elapsed - 0.5 or (el == self.last_elapsed and not getattr(obs, 'last_action', None) and self.steps > 2):
            self._new_game()
        self.last_elapsed = el
        if id(tools) != self._tools_id:
            self.table, self._tools_id = ToolTable(tools), id(tools)

        info = getattr(obs, 'info', None) or {}
        if self.steps == 0:
            self.unstick_probes = _safe_unstick(info.get('controls', ''))
            self.speedrun_genre, self.speedrun_tactic = _classify_speedrun(info)

        W, H, delta, sig, sig_dist, skey, img_act, img_coach = self._prepare_frame(obs, info)

        refused = _refusal(getattr(obs, 'last_action', None))
        if refused and self.last_tool == 'sequence':
            self.seq_refusals += 1
            if self.seq_refusals >= 3:
                self.use_sequence = False
        elif self.last_tool == 'sequence':
            self.seq_refusals = 0

        self.frames.append((el, img_coach))
        self.steps += 1

        if not MANAGER.ready():
            self.mode = 'no-model'
            ops = parse_program(self.unstick_probes[self.unstick_i % len(self.unstick_probes)])
            self.unstick_i += 1
            action = Compiler(W, H, self.table, self.pointer).compile(ops, self.use_sequence)
            self.last_tool, self.last_action = action.tool, f'[no-model] {fmt_program(ops)}'
            self.log.append({'t': el, 'cmd': fmt_program(ops), 'change': None, 'key': None})
            return action, 1.0

        plan_dist = _sig_dist(sig, self.plan_sig)
        scene_changed = (plan_dist > SCENE_DIST_CHANGE) or (sig_dist > SCENE_DIST_CHANGE) or (delta > BIG_CHANGE)
        if scene_changed:
            self.seq_busy_until = 0.0
            if delta > BIG_CHANGE:
                self.noop_counts.clear()

        since = None if self.plan_t is None else el - self.plan_t
        need_plan = (since is None or since >= T('PLAN_EVERY_S')
                     or (self.frozen >= 3 and since >= T('PLAN_MIN_GAP_S'))
                     or (scene_changed and since >= T('PLAN_MIN_GAP_S'))
                     or (self._looping() and since >= T('PLAN_MIN_GAP_S')))

        if self.pending_plan is not None and self.pending_plan.done():
            try:
                req_epoch, asked_el, advice = self.pending_plan.result()
            except Exception as e:
                print('coach error:', repr(e)[:200])
                req_epoch, asked_el, advice = self.epoch, el, ''
            self.pending_plan = None
            if req_epoch == self.epoch and advice and el - asked_el <= COACH_STALE_S:
                self._read_advice(advice, el)
                self.plan_sig = sig
            else:
                # Allow quick retry after PLAN_MIN_GAP_S instead of waiting full PLAN_EVERY_S
                self.plan_t = el - T('PLAN_EVERY_S') + T('PLAN_MIN_GAP_S')

        if need_plan and self.pending_plan is None and BACKGROUND_COACH.available(self.epoch):
            self.pending_plan = BACKGROUND_COACH.start(self.epoch, el, self._plan_request(info, el, refused))
            self.plan_t = el
            self.plan_sig = sig

        # Protect active atomic bursts (clicks/drag/type) until ~0.35s before completion
        if el < self.seq_busy_until and not scene_changed and (not self.table.schemas or self.table.has('skip')):
            self.mode = 'burst-skip'
            self.last_tool, self.last_action = 'skip', '[burst-skip] keep running sequence'
            return Action('skip'), T('ACT_SECONDS')

        if self.frozen >= 3 and self.coach_act:
            self.mode = 'coach-act'
            text = self.coach_act
            self.coach_act = ''
            pad = T('ACT_SECONDS')
        elif self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0:
            self.mode = 'unstick'
            text = self.unstick_probes[self.unstick_i % len(self.unstick_probes)]
            self.unstick_i += 1
            pad = T('ACT_SECONDS')
        else:
            self.mode = 'act'
            text = MANAGER.generate(SYSTEM_ACT, [img_act], self._act_prompt(info, el, refused, skey), '',
                                    T('ACT_MAX_TOKENS'), 'line', timeout=45)
            pad = T('ACT_SECONDS')

        ops = parse_program(text)
        if hasattr(self, '_break_repeat'):          # repeat breaker (cell 12b); no-op when the cell is absent
            ops = self._break_repeat(ops)
        cmd_check = fmt_program(ops) or 'skip'
        if self.mode == 'act' and self.frozen >= 3 and self.noop_counts.get(skey, {}).get(cmd_check, 0) >= 2:
            self.mode = 'unstick-noop'
            text = self.unstick_probes[self.unstick_i % len(self.unstick_probes)]
            self.unstick_i += 1
            ops = parse_program(text)

        exec_ops = self._expand_macros(ops)
        comp = Compiler(W, H, self.table, self.pointer)
        action = comp.compile(exec_ops, self.use_sequence)
        if comp.is_atomic_burst and comp.seq_duration_ms >= 350:
            self.seq_busy_until = el + max(0.0, min(1.5, comp.seq_duration_ms / 1000.0 - 0.35))
        else:
            self.seq_busy_until = 0.0
        self.pointer = (comp.px, comp.py)
        self.last_tool = action.tool
        cmd = fmt_program(ops) or 'skip'
        self.last_action = f'[{self.mode}] {cmd}'
        self.log.append({'t': el, 'cmd': cmd, 'change': None, 'key': skey if ops else None})
        return action, pad

    def _expand_macros(self, ops):
        tx, ty = 500, 500
        if self.prev_motion_xy is not None:
            tx = _clamp(self.prev_motion_xy[0] + self.motion_vel[0], 20, 979)
            ty = _clamp(self.prev_motion_xy[1] + self.motion_vel[1], 20, 979)
        elif self.salient_xy:
            tx, ty = self.salient_xy[0]
        expanded = []
        for o in ops:
            if o['op'] == 'aim_motion':
                expanded.append({'op': 'hold', 'keys': o['keys'], 'buttons': ['left'], 'xy': (tx, ty), 'ms': o['ms']})
            elif o['op'] == 'strafe_fire':
                half = max(120, o['ms'] // 2)
                expanded.append({'op': 'hold', 'keys': o['k1'], 'buttons': ['left'], 'xy': (tx, ty), 'ms': half})
                expanded.append({'op': 'hold', 'keys': o['k2'], 'buttons': ['left'], 'xy': (tx, ty), 'ms': half})
            else:
                expanded.append(o)
        return expanded[:12]

    def _looping(self):
        if len(self.log) < 4:
            return False
        last = list(self.log)[-4:]
        same = len({e['cmd'] for e in last}) == 1
        changes = [e['change'] for e in last if e['change'] is not None]
        return same and bool(changes) and max(changes) < 0.02

    def _score_stalled(self):
        if len(self.num_scores) < 3:
            return None
        last3 = list(self.num_scores)[-3:]
        vals = [v for _, v in last3]
        span = last3[-1][0] - last3[0][0]
        if span >= 28.0 and max(vals) <= min(vals):
            return vals[-1], span
        return None

    # -- prompts (ordered static -> semi-static -> dynamic for SGLang prefix caching) --------------------
    def _brief(self, info):
        parts = []
        for key in ('title', 'genre'):
            if info.get(key):
                parts.append(f'{key.capitalize()}: {info[key]}')
        parts.append(f"Brief: {info.get('description', '')}")
        parts.append(f"Controls: {info.get('controls', '')}")
        if self.speedrun_tactic:
            parts.append(self.speedrun_tactic)
        return '\n'.join(parts)

    def _log_text(self, n):
        rows = []
        for e in list(self.log)[-n:]:
            ch = '?' if e['change'] is None else f"{100 * e['change']:.1f}%"
            rows.append(f"  t={e['t']:.0f}s: {e['cmd'][:90]} -> screen change {ch}")
        return '\n'.join(rows) if rows else '  (none yet)'

    def _warnings(self, refused, skey, for_coach=False):
        w = []
        if refused:
            w.append(f'The game refused your previous input: {refused}')
        if self.frozen >= 3:
            w.append(f'The screen has not changed for {self.frozen} replies: your inputs are not working. '
                     'Try something different (click a visible button, Enter, Space, other keys).')
        if self._looping():
            w.append('You repeated the same input 4 times with almost no effect. Change it.')
        if for_coach:
            stalled = self._score_stalled()
            if stalled is not None:
                w.append(f'SCORE STALLED at {stalled[0]:g} for {stalled[1]:.0f}s! Current tactic stopped scoring; change strategy.')
        dead = sorted(c for c, cnt in self.noop_counts.get(skey, {}).items() if cnt >= 2)[:5]
        if dead:
            w.append('On this screen these inputs did nothing: ' + ' | '.join(d[:60] for d in dead))
        return '\n'.join(w)

    def _time(self, info, el):
        rem = info.get('remaining_s')
        return f'Game time: {el:.0f} s played' + (f', {float(rem):.0f} s left.' if rem is not None else '.')

    def _act_prompt(self, info, el, refused, skey):
        text = [self._brief(info)]
        if self.notes:
            text.append('NOTES from your coach:\n' + self.notes)
        text.append(self._time(info, el))
        if self.motion_text:
            text.append(self.motion_text)
        if self.salient_xy:
            text.append('Targets: ' + ' '.join(f'({x},{y})' for x, y in self.salient_xy))
        text.append('Recent inputs (oldest first):\n' + self._log_text(4))
        w = self._warnings(refused, skey)
        if w:
            text.append('WARNING: ' + w)
        text.append('The screenshot is NOW. Your commands:')
        return '\n'.join(text)

    def _plan_request(self, info, el, refused):
        imgs = self._plan_images(el)
        text = [self._brief(info)]
        if self.notes:
            text.append('Your previous notes:\n' + self.notes)
        text.append(self._time(info, el))
        if self.scores:
            text.append('Score readings so far: ' + ', '.join(f'{t:.0f}s: {s}' for t, s in self.scores))
        if self.motion_text:
            text.append(self.motion_text)
        if self.salient_xy:
            text.append('Targets: ' + ' '.join(f'({x},{y})' for x, y in self.salient_xy))
        text.append('Recent inputs (oldest first):\n' + self._log_text(8))
        w = self._warnings(refused, _screen_key(self.prev_small), for_coach=True)
        if w:
            text.append('WARNING: ' + w)
        ages = ', '.join(f'{el - t:.0f} s ago' for t, _ in imgs[:-1])
        text.append(f'Screenshots: {ages + ", " if ages else ""}and NOW (last).')
        return (SYSTEM_PLAN, [im for _, im in imgs], '\n'.join(text), 'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan')

    def _read_advice(self, out, el):
        fields = {}
        for line in out.splitlines():
            m = re.match(r'\s*(SCREEN|SCORE|RULES|LEARNED|PLAN|ACT)\s*:\s*(.*)', line)
            if m:
                fields[m.group(1)] = m.group(2).strip()
        notes = []
        if fields.get('SCREEN'):
            notes.append(f"SCREEN: {fields['SCREEN'][:200]}")
        if fields.get('RULES'):
            self.rules_mem = _merge_mem(self.rules_mem, fields['RULES'], cap=300)
        if self.rules_mem:
            notes.append(f"RULES: {self.rules_mem}")
        if fields.get('LEARNED'):
            self.learned_mem = _merge_mem(self.learned_mem, fields['LEARNED'], cap=300)
        if self.learned_mem:
            notes.append(f"LEARNED: {self.learned_mem}")
        if fields.get('PLAN'):
            notes.append(f"PLAN: {fields['PLAN'][:240]}")
        if notes:
            self.notes = '\n'.join(notes)
        act_line = (fields.get('ACT') or '').strip()
        if act_line and parse_program(act_line):
            self.coach_act = act_line
        sc = fields.get('SCORE', '').strip()
        if sc and sc != '?':
            self.scores.append((el, sc[:24]))
            nv = _parse_num_score(sc)
            if nv is not None:
                prev_best = max((v for _, v in self.num_scores), default=nv)
                if nv > prev_best:
                    self.noop_counts.clear()
                self.num_scores.append((el, nv))

    def _plan_images(self, el):
        frames = list(self.frames)
        now = frames[-1]
        chosen = []
        for age in (8.0, 3.0):
            older = [f for f in frames[:-1] if f[0] <= el - age + 0.6]
            if older and all(older[-1][0] != c[0] for c in chosen):
                chosen.append(older[-1])
        return chosen + [now]
