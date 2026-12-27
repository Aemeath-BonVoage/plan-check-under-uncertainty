"""核对收发过程：对着本机的假服务器，不联网。python test_http.py"""
import json, shutil, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import llm

KEY, LOG, FAIL = 'sk-test-0123456789', [], []
ANS = '{"steps": [{"action": "收臂", "target": "无"}]}'


class Server(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_POST(self):
        LOG.append((self.path, {k.lower(): v for k, v in self.headers.items()}, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
        if FAIL:
            code, head, text = FAIL.pop(0); self.send_response(code)
            for h in head: self.send_header(*h)
            self.end_headers(); self.wfile.write(text.encode()); return
        if self.path == '/v1/messages':
            ev = [{'type': 'message_start', 'message': {'model': 'm-real', 'usage': {'input_tokens': 100, 'cache_read_input_tokens': 5, 'output_tokens': 1}}},
                  {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'thinking', 'thinking': '', 'signature': ''}}, {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'signature_delta', 'signature': 'SIG'}},
                  {'type': 'content_block_start', 'index': 1, 'content_block': {'type': 'text', 'text': ''}}, {'type': 'ping'}]
            ev += [{'type': 'content_block_delta', 'index': 1, 'delta': {'type': 'text_delta', 'text': c}} for c in ANS]
            ev += [{'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 40}}, {'type': 'message_stop'}]
        else:
            ev = [{'model': 'm-real', 'choices': [{'delta': {'reasoning_content': '想'}, 'finish_reason': None}]}]
            ev += [{'model': 'm-real', 'choices': [{'delta': {'content': c}, 'finish_reason': None}]} for c in '```json\n' + ANS + '\n```']
            ev += [{'choices': [{'delta': {}, 'finish_reason': 'stop'}]}, {'choices': [], 'usage': {'prompt_tokens': 200, 'completion_tokens': 50}}]
        if self.path.startswith('/cut'): ev = ev[:5]
        if self.path.startswith('/nousage'): ev = ev[:-1]
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream; charset=utf-8'); self.end_headers()
        for e in ev: self.wfile.write(f'data: {json.dumps(e, ensure_ascii=False)}\n\n'.encode())
        if self.path != '/v1/messages': self.wfile.write(b'data: [DONE]\n\n')


def error(api):
    try: llm.ask(api, Q)
    except llm.ApiError as e: return str(e)
    raise AssertionError('应该报错')


def refused(text):
    f.write_text(text, encoding='utf-8')
    try: llm.load(f)
    except llm.ApiError as e: assert KEY not in str(e); return str(e)
    raise AssertionError('应该报错')


srv = ThreadingHTTPServer(('127.0.0.1', 0), Server); threading.Thread(target=srv.serve_forever, daemon=True).start()
base, box, llm.WAIT, Q, WANT = f'http://127.0.0.1:{srv.server_port}', Path(tempfile.mkdtemp()), 0.01, [{'role': 'user', 'content': '问'}], [{'动作': '收臂', '对象': None}]
f = box / '接口密钥.ini'
try:
    # 读设置：记事本存的带 BOM、密钥带引号、“同 A”、没填密钥的跳过
    f.write_text(f'[A]\n格式 = anthropic\n地址 = {base}/v1/\n模型 = m\n密钥 = "{KEY}"\n思考强度 = medium\n限定格式 = schema\n输入价 = 4\n输出价 = 20\n'
                 f'[B]\n格式 = openai\n地址 = {base}\n模型 = m\n密钥 = 同 A\n限定格式 = json\n输入价 = 1\n输出价 = 2\n重复 = 3\n[空]\n密钥 =\n', encoding='utf-8-sig')
    api = llm.load(f); A, B = api['A'], api['B']; assert list(api) == ['A', 'B'] and B['密钥'] == KEY and B['重复'] == 3 and not A['官方']
    # Claude 的格式
    plan, content, n = llm.ask(A, Q); path, head, body = LOG[-1]
    assert plan == WANT and content[0] == {'type': 'thinking', 'thinking': '', 'signature': 'SIG'} and (n['输入token'], n['输出token'], n['模型']) == (105, 40, 'm-real')
    assert abs(n['花费_美元'] - (105 * 4 + 40 * 20) / 1e6) < 1e-9 and path == '/v1/messages' and head['x-api-key'] == KEY and head['anthropic-version'] == '2026-10-21'
    assert body['output_config'] == {'effort': 'medium', 'format': {'type': 'json_schema', 'schema': llm.SCHEMA}} and not {'temperature', 'thinking'} & set(body)
    llm.ask(A, Q + [{'role': 'assistant', 'content': content}, {'role': 'user', 'content': '重写'}]); assert LOG[-1][2]['messages'][1]['content'] == content, '思考内容没有原样传回'
    # DeepSeek 和中转站的格式
    plan, content, n = llm.ask(B, Q); path, head, body = LOG[-1]
    assert plan == WANT and '想' not in content and path == '/chat/completions' and head['authorization'] == 'Bearer ' + KEY and body['response_format'] == {'type': 'json_object'} and body['messages'][0]['role'] == 'system'
    assert (n['输入token'], n['输出token'], n['token数是估计的']) == (200, 50, False) and llm.ask({**B, '地址': base + '/nousage'}, Q)[2]['token数是估计的']
    # 限流和繁忙会重试；密钥错误不重试，报错里没有密钥；不跟着跳转；中途断开要报错
    FAIL += [(429, [('retry-after', '0')], 'busy'), (529, [], 'busy')]; k = len(LOG); assert llm.ask(B, Q)[0] == WANT and len(LOG) == k + 3
    FAIL += [(401, [], f'Incorrect API key provided: {KEY}, sk-abcd****wxyz')]; k = len(LOG); e = error(B); assert '401' in e and KEY not in e and 'wxyz' not in e and len(LOG) == k + 1
    FAIL += [(302, [('Location', base + '/steal')], '')]; k = len(LOG); assert '302' in error(B) and len(LOG) == k + 1, '跟着跳转了'
    assert '断了' in error({**B, '地址': base + '/cut'})
    # 填错时说得清楚
    assert '[3]' in refused(f'[C]\n格式 = openai\n{KEY}\n') and '[1]' in refused(f'{KEY}\n[C]\n') and '[3]' in refused(f'[C]\n密钥 = {KEY}\n[C]\n')
    f.write_bytes(f'[C]\n密钥 = {KEY}\n'.encode('gbk'))
    try: llm.load(f); raise AssertionError('应该报错')
    except llm.ApiError as e: assert 'UTF-8' in str(e)
    f.write_text(f'[Claude Opus 5.6]\n密钥 = {KEY}\n[Claude Haiku 5.5]\n密钥 =\n', encoding='utf-8'); api = llm.load(f)
    assert list(api) == ['Claude Opus 5.6', 'Claude Sonnet 5.6'] and api['Claude Sonnet 5.6']['密钥'] == KEY and api['Claude Sonnet 5.6']['模型'] == 'claude-sonnet-5-6' and all(a['官方'] for a in api.values())
    C = f'[C]\n格式 = openai\n密钥 = {KEY}\n'
    assert 'https' in refused(C + '模型 = m\n地址 = http://example.com\n') and '模型名' in refused(C + '地址 = https://example.com\n') and '数字' in refused(C + '模型 = m\n地址 = https://example.com\n输入价 =\n')
finally: srv.shutdown(); shutil.rmtree(box)
assert llm.KEYS.name == '接口密钥.ini' and llm.KEYS.parent == Path(llm.__file__).resolve().parent.parent and llm.load('接口示例.ini') == {}
print('收发过程全部通过（没有联网）')
