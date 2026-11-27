# Agent file for offline scoring on the jam-game test set.
# The scoring script plays each game in its own process and loads this file there. Gemma stays loaded once in the
# notebook and answers over http://127.0.0.1:<GGA_GEMMA_PORT>, so no game reloads the 62 GB model.
# Settings come from the environment (the scoring script's --env KEY=VALUE):
#   GGA_FLAGS     e.g. "V3_ENABLE=1,PROBE_ENABLE=1,SCORE_ENABLE=0,CONTROLLERS_ENABLE=0,QUIET_HINT_S=6.0"
#   GGA_AGENT_DIR folder holding v2_cell.py and v3_cell.py (default: this file's folder, else /tmp/gga_agents)
#   GGA_GEMMA_PORT port of the Gemma server (default 8765)
import base64, io, json, os, urllib.request

_DIR = os.environ.get('GGA_AGENT_DIR') or (os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals()
                                           else '/tmp/gga_agents')
_PORT = int(os.environ.get('GGA_GEMMA_PORT', '8765'))

model = processor = 'remote'            # the v2 agent reads these globals; any non-None value means "Gemma available"
for _name in ('v2_cell.py', 'v3_cell.py'):
    with open(os.path.join(_DIR, _name)) as _f:
        exec(compile(_f.read(), _name, 'exec'), globals())


def _parse_flags(text):
    """'A=1,B=0,C=6.5' -> {'A': True, 'B': False, 'C': 6.5}; unknown names are ignored by the caller."""
    out = {}
    for item in (text or '').split(','):
        if '=' not in item:
            continue
        key, value = (s.strip() for s in item.split('=', 1))
        low = value.lower()
        if low in ('1', 'true', 'on', 'yes'):
            out[key] = True
        elif low in ('0', 'false', 'off', 'no'):
            out[key] = False
        else:
            try:
                out[key] = float(value) if '.' in value else int(value)
            except ValueError:
                out[key] = value
    return out


APPLIED_FLAGS = {k: v for k, v in _parse_flags(os.environ.get('GGA_FLAGS', '')).items() if k in globals()}
globals().update(APPLIED_FLAGS)


def _png(frame):
    buf = io.BytesIO()
    frame.save(buf, 'PNG')
    return base64.b64encode(buf.getvalue()).decode()


def _remote(payload, timeout=60):
    req = urllib.request.Request(f'http://127.0.0.1:{_PORT}/generate', data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())['text']


_LocalAgent = Agent


class Agent(_LocalAgent):
    """The notebook's agent (v2, plus v3 when V3_ENABLE), with Gemma calls sent to the notebook's server."""

    def _ask_model(self, frame, text):
        frame = frame.copy()
        frame.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        rules = RULES_HEAD + (RULES_MACRO if self.macros else '') + RULES_TAIL
        return _remote({'system': rules, 'text': text, 'image': _png(frame), 'prefix': START,
                        'max_new_tokens': MAX_NEW_TOKENS, 'lookup': 20})

    def _ask_text(self, frame, system, text, max_new_tokens=12):
        frame = frame.copy()
        frame.thumbnail((IMAGE_SIDE, IMAGE_SIDE))
        return _remote({'system': system, 'text': text, 'image': _png(frame), 'prefix': '',
                        'max_new_tokens': max_new_tokens, 'lookup': 0})
