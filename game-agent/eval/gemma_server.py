# ===================== Gemma server (loaded once, used by every game process) =====================
# Serves POST /generate on 127.0.0.1:GEMMA_PORT. One request at a time (a lock), so each game sees the same reply
# latency it would see in the competition. Uses the `model` and `processor` the setup cell loaded.
import base64, io, json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image

GEMMA_PORT = 8765
_gemma_lock = threading.Lock()
SERVER_STATS = {'requests': 0, 'errors': 0, 'seconds': 0.0}


def gemma_generate(system, text, image, prefix='', max_new_tokens=64, lookup=0):
    import time
    import torch
    messages = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]},
                {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': text}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True) + prefix
    inputs = processor(text=prompt, images=[image], return_tensors='pt').to(model.device)
    extra = {'prompt_lookup_num_tokens': lookup} if lookup else {}
    t0 = time.time()
    with _gemma_lock, torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **extra)
    SERVER_STATS['seconds'] += time.time() - t0
    return prefix + processor.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            image = Image.open(io.BytesIO(base64.b64decode(body['image']))).convert('RGB')
            text = gemma_generate(body['system'], body['text'], image, body.get('prefix', ''),
                                  int(body.get('max_new_tokens', 64)), int(body.get('lookup', 0)))
            data, code = json.dumps({'text': text}).encode(), 200
            SERVER_STATS['requests'] += 1
        except Exception as exc:                            # the agent turns a failed call into its fallback
            SERVER_STATS['errors'] += 1
            data, code = json.dumps({'error': f'{type(exc).__name__}: {exc}'}).encode(), 500
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):                            # keep the notebook log readable
        pass


gemma_server = ThreadingHTTPServer(('127.0.0.1', GEMMA_PORT), _Handler)
threading.Thread(target=gemma_server.serve_forever, daemon=True).start()
print(f'Gemma server listening on 127.0.0.1:{GEMMA_PORT}')
