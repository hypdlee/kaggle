# ===================== 12e. Coach as one running conversation (after Daniel Franzen's ARC-AGI-3 write-up) =====
# The 0.360 coach sees a fresh ~3k-token snapshot every 15 s and keeps only three short note lines between calls.
# Here each game's coach calls form one conversation: earlier turns (text and the coach's own replies, including its
# reasoning when thinking is on) stay in the prompt, so the coach builds on what it worked out instead of starting
# over. Images go only in the newest turn, so the earlier turns are an unchanged prefix the server can reuse from its
# cache. When the history grows past CONVO_MAX_CHARS it is cut back to CONVO_KEEP_CHARS in one step (oldest turns
# first), so the cached prefix survives many calls between cuts.
import json as _json
import urllib.request as _urlreq

COACH_CONVO = globals().get('COACH_CONVO', True)
COACH_THINK = globals().get('COACH_THINK', True)
CONVO_MAX_CHARS = 56000        # about 17k tokens of history (the server context is 32k)
CONVO_KEEP_CHARS = 30000
CONVO_THINK_TOKENS = 1400      # reasoning + answer budget per coach call with thinking on
CONVO_TIMEOUT_S = 40

CONVO_NOTE = (
    '\nThis is one running conversation for the whole game: your earlier turns are above, newest last. Build on '
    'what you already worked out (controls, rules, what killed you, what scored), correct it when the screen shows '
    'otherwise, and do not repeat tactics you already found useless.')
CONVO_THINK_NOTE = ' Think briefly (a few sentences) before answering, then give the five lines.'

if COACH_CONVO:
    COACH_STALE_S = 22.0 if COACH_THINK else 14.0


def _cv_trace(mode, ok, secs, out, think_chars, fell_back):
    tr = globals().get('_trace')          # the offline eval's per-step trace; absent in the submission
    if tr is not None:
        try:
            tr({'k': 'model', 'mode': 'convo' + ('-fallback' if fell_back else ''), 's': round(secs, 2), 'ok': ok,
                'out': (out or '')[:200], 'think': think_chars})
        except Exception:
            pass


class _ConvoHist:
    def __init__(self):
        self.turns = []            # (user_text, assistant_text)
        self.cuts = 0

    def chars(self):
        return sum(len(u) + len(a) for u, a in self.turns)

    def add(self, user, assistant):
        self.turns.append((user, assistant))
        if self.chars() > CONVO_MAX_CHARS:
            while self.turns and self.chars() > CONVO_KEEP_CHARS:
                self.turns.pop(0)
            self.cuts += 1


class ConvoClient(FlashNextBackend):
    """Coach client: a request may carry the game's history as a 7th item; without it this is the plain backend."""

    def generate(self, system, images, text, prefill, max_new, mode, hist=None):
        if not isinstance(hist, _ConvoHist):
            return FlashNextBackend.generate(self, system, images, text, prefill, max_new, mode)
        msgs = [{'role': 'system', 'content': system + CONVO_NOTE + (CONVO_THINK_NOTE if COACH_THINK else '')}]
        for u, a in hist.turns:
            msgs.append({'role': 'user', 'content': u})
            msgs.append({'role': 'assistant', 'content': a})
        content = [{'type': 'image_url', 'image_url': {'url': self._data_url(im)}} for im in images]
        content.append({'type': 'text', 'text': text})
        msgs.append({'role': 'user', 'content': content})
        body = {
            'model': self.model, 'messages': msgs,
            'max_tokens': int(CONVO_THINK_TOKENS if COACH_THINK else max_new),
            'chat_template_kwargs': {'enable_thinking': bool(COACH_THINK)},
            'skip_special_tokens': True,
        }
        if COACH_THINK:
            body.update(temperature=0.6, top_p=0.95, top_k=20)
        else:
            body.update(temperature=0.0, top_p=1.0, top_k=1)
        t0 = time.time()

        def _call(b):
            req = _urlreq.Request(f'{self.url}/v1/chat/completions', data=_json.dumps(b).encode(),
                                  headers={'Content-Type': 'application/json'})
            with _urlreq.urlopen(req, timeout=CONVO_TIMEOUT_S) as r:
                msg = _json.loads(r.read())['choices'][0]['message']
            a = (msg.get('content') or '').strip()
            rs = (msg.get('reasoning_content') or '').strip()
            mm = re.search(r'(?s)<think>(.*?)</think>', a)
            if mm:
                rs = rs or mm.group(1).strip()
                a = a.replace(mm.group(0), '').strip()
            if '<think>' in a and '</think>' not in a:          # reasoning cut off by the token limit
                rs, a = rs or a.replace('<think>', '').strip(), ''
            return a, rs

        fell_back = False
        try:
            answer, reasoning = _call(body)
        except Exception as e:
            _cv_trace(mode, 'err', time.time() - t0, repr(e)[:200], 0, False)
            raise
        if COACH_THINK and not re.search(r'(PLAN|ACT)\s*:', answer):
            # the reasoning used the whole budget: answer again at once without thinking, same conversation
            fell_back = True
            body.update(max_tokens=int(max_new), temperature=0.0, top_p=1.0, top_k=1,
                        chat_template_kwargs={'enable_thinking': False})
            answer, _ = _call(body)
        _cv_trace(mode, 'ok', time.time() - t0, answer, len(reasoning), fell_back)
        if prefill and answer and not answer.lstrip().upper().startswith(prefill.rstrip(':').upper()):
            i = answer.upper().find(prefill.rstrip(':').upper())
            answer = answer[i:] if i >= 0 else prefill + ' ' + answer
        kept = (f'<think>\n{reasoning[:3000]}\n</think>\n\n' if reasoning else '') + answer
        if answer:
            hist.add(text, kept)
        return answer


if COACH_CONVO:
    BACKGROUND_COACH.client = ConvoClient(FLASH_URL, SERVED_MODEL_NAME)
    _cv_orig_new_game = QwenAgent._new_game
    _cv_orig_plan_request = QwenAgent._plan_request

    def _cv_new_game(self):
        _cv_orig_new_game(self)
        self.cv_hist = _ConvoHist()

    def _cv_plan_request(self, info, el, refused):
        req = _cv_orig_plan_request(self, info, el, refused)
        hist = getattr(self, 'cv_hist', None)
        return tuple(req) + (hist,) if hist is not None else req

    QwenAgent._new_game = _cv_new_game
    QwenAgent._plan_request = _cv_plan_request
print('coach conversation', ('on, thinking ' + ('on' if COACH_THINK else 'off')) if COACH_CONVO else 'off')
