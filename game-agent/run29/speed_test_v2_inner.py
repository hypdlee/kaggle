import time, threading, random
from PIL import Image, ImageDraw
NL = chr(10)
def P(seed):
    r = random.Random(seed); im = Image.new('RGB', (IMG_SIDE, IMG_SIDE * 9 // 16), (20, 20, 40)); d = ImageDraw.Draw(im)
    for _ in range(60):
        x, y = r.randrange(im.size[0]), r.randrange(im.size[1]); d.rectangle([x, y, x + r.randrange(4, 40), y + r.randrange(4, 40)], fill=(r.randrange(256), r.randrange(256), r.randrange(256)))
    return im
ok = MANAGER.wait_until(2400); print('BENCH2 ready', ok, round(time.time() - NOTEBOOK_START_TIME), 's')
BRIEF = NL.join(['Title: Rock Run', 'Genre: arcade', 'Brief: Dodge the falling rocks and shoot the gold ones for points.', 'Controls: Arrow keys move, Space fires.'])
LOGT = NL.join('  t=' + str(30 + i) + 's: hold ArrowLeft 0.4s; press Space -> screen change while it ran: ' + str(i % 7) + '.0%' for i in range(8))
APROMPT = NL.join([BRIEF, 'Game time: 40 s played, 560 s left.', 'NOTES from your coach:', 'SCREEN: ship bottom centre. PLAN: dodge left, fire at gold.', 'Recent inputs (oldest first):', LOGT, 'The screenshot is NOW. Your commands:'])
A = {'n': 0, 'secs': [], 'run': False}
def actor():
    while A['run']:
        t0 = time.time()
        try: MANAGER.generate(SYSTEM_ACT, [P(A['n'])], APROMPT, '', T('ACT_MAX_TOKENS'), 'line')
        except Exception as e: print('BENCH2 actor error', repr(e)[:120])
        A['secs'].append(time.time() - t0); A['n'] += 1; time.sleep(T('ACT_SECONDS'))
def stats(xs):
    xs = sorted(xs)
    return 'n=' + str(len(xs)) + ' mean=' + str(round(sum(xs) / max(1, len(xs)), 2)) + 's p90=' + str(round(xs[int(0.9 * (len(xs) - 1))], 2) if xs else 0) + 's'
A['run'] = True; th = threading.Thread(target=actor, daemon=True); th.start(); time.sleep(20); A['run'] = False; th.join(30)
print('BENCH2 actor alone', stats(A['secs']))
coach = FlashNextBackend(FLASH_URL, SERVED_MODEL_NAME)
for think in (4000, 2000):
    COACH_THINK = think; convo = CoachConvo(); A['secs'] = []; A['run'] = True; th = threading.Thread(target=actor, daemon=True); th.start(); late = 0; ts = []
    for k in range(4):
        text = ([BRIEF] if k == 0 else []) + ['Game time: ' + str(40 + 15 * k) + ' s played.', 'Recent inputs (oldest first):', LOGT, 'Screenshots: 10 s ago, 5 s ago and NOW, then a CHANGES image.']
        f0 = COACH_STATS['fallbacks']; t0 = time.time()
        try: out = coach.generate(SYSTEM_PLAN, [P(100 * k + i) for i in range(3)] + [P(999)], NL.join(text), 'SCREEN:', T('PLAN_MAX_TOKENS'), 'plan', None, convo)
        except Exception as e:
            out = ''; print('BENCH2 coach error', repr(e)[:200])
        dt = time.time() - t0; ts.append(dt); late += dt > COACH_STALE_S
        print('BENCH2 think=' + str(think) + ' call ' + str(k + 1) + ': ' + str(round(dt, 1)) + 's fallback=' + str(COACH_STATS['fallbacks'] - f0) + ' convo_tokens=' + str(convo.tokens) + ' reply_chars=' + str(len(out)))
    A['run'] = False; th.join(30)
    print('BENCH2 SUMMARY think=' + str(think) + ': coach mean ' + str(round(sum(ts) / len(ts), 1)) + 's max ' + str(round(max(ts), 1)) + 's, over ' + str(COACH_STALE_S) + 's: ' + str(late) + '/' + str(len(ts)) + '; actor while coach thinks ' + stats(A['secs']))
COACH_THINK = 4000
