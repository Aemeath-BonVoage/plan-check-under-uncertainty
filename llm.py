"""调用大语言模型：Claude、DeepSeek、Gemini、中转站都从这里走，只用 Python 自带的库。

接口和密钥写在上一级文件夹的“接口密钥.ini”，写法见“接口示例.ini”。
python llm.py    逐个试一下填好的接口，每个问一句
"""
import configparser, json, re, time, urllib.error, urllib.request
from pathlib import Path
from urllib.parse import urlsplit

KEYS = Path(__file__).resolve().parent.parent / '接口密钥.ini'
EXAMPLE = Path(__file__).resolve().parent / '接口示例.ini'
OFFICIAL = ('api.anthropic.com', 'api.deepseek.com', 'generativelanguage.googleapis.com')
MAX_TOKENS, TIMEOUT, WAIT = 32000, 300, 2.0

SYSTEM = """你为墙面开槽机器人编写操作步骤。根据墙面信息和施工要求，写出从开工到切完最后一条槽的全部步骤。

机器人沿墙左右移动。参考标记 T0 在最左边，位置 u = 0，机器人从这里出发，向右 u 增大。

动作（action）和对象（target）：
- 收臂：收回机械臂。对象写“无”。
- 精对位：用参考标记 T0 确定机器人与墙的相对位置。对象写 T0。
- 到站：底盘移动到某条槽或某个标记的位置。对象写槽或标记的编号。
- 看标记：停在原地重新观测一个标记，使定位误差降到最低。对象写标记的编号。
- 切割：切一条槽。对象写槽的编号。

规则：
1. 开工时机械臂是伸出的，每次切割以后也是伸出的。到站、精对位、看标记之前，机械臂必须已经收回。
2. 第一次切割之前必须做过精对位。
3. 切一条槽之前，底盘必须已经到这条槽的位置。
4. 标记在视野内才能精对位或看标记：机器人的位置减去标记的位置，须在 -0.38 m 到 +0.44 m 之间。
5. 承重墙上不得切横槽。
6. 只切施工要求里要切的槽，每条切一次，按要求的次序切。
7. 每次切割时，误差范围 E 不得超过这条槽的允许误差。E 这样算（长度用 m，误差用 mm）：
   L 是上次精对位或看标记以后走过的总路程，u 是当前位置；
   s = √(0.333 + 11.55 × L)，w = √(s² + (0.6 × u)²)；
   L = 0 时 E = 2 × w；L > 0 时 E = 2 × max(1.4 × s, w)。

只输出 JSON，不写别的文字。写法如下（只示意格式）：
{"steps": [{"action": "收臂", "target": "无"}, {"action": "到站", "target": "S1"}]}"""

TARGETS = ['无'] + [f'S{k}' for k in range(1, 7)] + [f'T{k}' for k in range(6)]
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['steps'], 'properties': {'steps': {'type': 'array', 'items': {
    'type': 'object', 'additionalProperties': False, 'required': ['action', 'target'],
    'properties': {'action': {'type': 'string', 'enum': ['收臂', '精对位', '到站', '看标记', '切割']}, 'target': {'type': 'string', 'enum': TARGETS}}}}}}


class ApiError(Exception):
    """接口报错。文字里已经去掉密钥。"""


def load(path=KEYS):
    """读接口设置，只返回填了密钥的。"""
    if not Path(path).exists(): raise ApiError(f'没有找到 {path}，请先照“接口示例.ini”建一个')
    ini, out = configparser.ConfigParser(interpolation=None), {}
    try: ini.read([EXAMPLE, path], encoding='utf-8-sig')          # 密钥文件里没写的，用示例里的值
    except UnicodeDecodeError: raise ApiError('密钥文件的编码不对，请用记事本“另存为”，编码选 UTF-8') from None
    except configparser.Error as e:                               # 原来的报错会带出那一行的内容，可能是密钥，只报行号
        line = [n for n, _ in getattr(e, 'errors', None) or []] or [getattr(e, 'lineno', '?')]
        raise ApiError(f'密钥文件第 {line} 行写法不对，要写成“项目 = 内容”，接口名不能重复') from None
    for name in ini.sections():
        s = ini[name]; clean = lambda k, d='': (s.get(k) or d).strip().strip('"“”\'')
        key = clean('密钥')
        if key.startswith('同'): key = (ini.get(key[1:].strip(), '密钥', fallback='') or '').strip().strip('"“”\'')
        if not key: continue
        c = {'名称': name, '格式': clean('格式').lower(), '地址': clean('地址').rstrip('/'), '模型': clean('模型'), '密钥': key, '思考强度': clean('思考强度'), '限定格式': clean('限定格式', '否').lower()}
        u = urlsplit(c['地址'])
        if c['格式'] not in ('anthropic', 'openai'): raise ApiError(f'[{name}] 的格式要写 anthropic 或 openai')
        if not c['模型']: raise ApiError(f'[{name}] 没有填模型名')
        if u.scheme != 'https' and u.hostname != '127.0.0.1': raise ApiError(f'[{name}] 的地址要以 https:// 开头，否则密钥会明文传输')
        if not key.isascii() or ' ' in key: raise ApiError(f'[{name}] 的密钥里有空格或中文，请重新粘贴')
        try: c['价格'], c['重复'] = (float(clean('输入价')), float(clean('输出价'))), int(clean('重复', '1'))
        except ValueError: raise ApiError(f'[{name}] 的输入价、输出价、重复要填数字，否则花费上限不起作用') from None
        c['官方'] = u.hostname in OFFICIAL; out[name] = c
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a): return None                  # 不跟着跳转，免得把密钥带到别的网站


_opener = urllib.request.build_opener(_NoRedirect)


def _post(api, url, head, body):
    """发请求，逐条返回流式数据。限流和服务器繁忙时等一会儿再试，最多 5 次。"""
    hide = lambda t: re.sub(r'sk-[\w\-*]{4,}', '***', str(t).replace(api['密钥'], '***'))[:300]
    data = json.dumps(body, ensure_ascii=False).encode(); head = {'Content-Type': 'application/json', 'User-Agent': 'step-check/1.0', **head}
    for k in range(5):
        try: r = _opener.open(urllib.request.Request(url, data, head), timeout=TIMEOUT); break
        except urllib.error.HTTPError as e:
            text = hide(e.read().decode('utf-8', 'replace'))
            if e.code not in (408, 409, 429, 500, 502, 503, 529) or k == 4: raise ApiError(f'HTTP {e.code} {text}') from None
            after = e.headers.get('retry-after', ''); time.sleep(min(60, float(after)) if after.replace('.', '', 1).isdigit() else WAIT * 2 ** k)
        except OSError as e:
            if k == 4: raise ApiError('连不上：' + hide(e)) from None
            time.sleep(WAIT * 2 ** k)
    try:
        with r:
            if 'event-stream' not in r.headers.get('Content-Type', ''): raise ApiError('返回的不是流式数据，地址可能不对：' + hide(r.read(300).decode('utf-8', 'replace')))
            for line in r:
                line = line.decode('utf-8').strip()
                if line.startswith('data:') and line[5:].strip() not in ('', '[DONE]'):
                    d = json.loads(line[5:])
                    if d.get('error'): raise ApiError('中途报错：' + hide(json.dumps(d['error'], ensure_ascii=False)))
                    yield d
    except (OSError, ValueError) as e: raise ApiError('连接中断：' + hide(e)) from None


def _anthropic(api, messages):
    body = {'model': api['模型'], 'max_tokens': MAX_TOKENS, 'system': SYSTEM, 'messages': messages, 'stream': True}; out = {}
    if api['思考强度']: out['effort'] = api['思考强度']
    if api['限定格式'] == 'schema': out['format'] = {'type': 'json_schema', 'schema': SCHEMA}
    if out: body['output_config'] = out
    base = re.sub(r'/v1$', '', api['地址']); blocks, use, model, stop = {}, {}, '', None
    for d in _post(api, base + '/v1/messages', {'x-api-key': api['密钥'], 'anthropic-version': '2026-10-21'}, body):
        t = d.get('type')
        if t == 'message_start': model = d['message'].get('model', ''); use.update(d['message'].get('usage') or {})
        elif t == 'content_block_start': blocks[d['index']] = dict(d['content_block'])
        elif t == 'content_block_delta':
            b, x = blocks[d['index']], d['delta']
            for k in ('text', 'thinking', 'signature'):
                if k in x: b[k] = (b.get(k) or '') + x[k]
        elif t == 'message_delta': stop = d['delta'].get('stop_reason') or stop; use.update({k: v for k, v in (d.get('usage') or {}).items() if v is not None})
    content = [blocks[k] for k in sorted(blocks)]                # 思考内容要原样传回去，接着对话时才能用
    text = next((b.get('text', '') for b in reversed(content) if b.get('type') == 'text'), '')
    n_in = sum(use.get(k) or 0 for k in ('input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))
    return text, content, model, stop, n_in, use.get('output_tokens') or 0


def _openai(api, messages):
    long = 'max_completion_tokens' if re.match(r'(gpt-[5-9]|o\d)', api['模型']) else 'max_tokens'
    body = {'model': api['模型'], long: MAX_TOKENS, 'messages': [{'role': 'system', 'content': SYSTEM}] + messages, 'stream': True, 'stream_options': {'include_usage': True}}
    if api['思考强度']: body['reasoning_effort'] = api['思考强度']
    if api['限定格式'] == 'json': body['response_format'] = {'type': 'json_object'}
    if api['限定格式'] == 'schema': body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'plan', 'strict': True, 'schema': SCHEMA}}
    text, model, stop, use = '', '', None, {}
    for d in _post(api, api['地址'] + '/chat/completions', {'Authorization': 'Bearer ' + api['密钥']}, body):
        model = d.get('model') or model; use = d.get('usage') or use
        for c in d.get('choices') or []: text += (c.get('delta') or {}).get('content') or ''; stop = c.get('finish_reason') or stop
    stop = {'stop': 'end_turn', 'length': 'max_tokens', 'content_filter': 'refusal'}.get(stop, stop)
    return text, text, model, stop, use.get('prompt_tokens') or 0, use.get('completion_tokens') or 0


def ask(api, messages):
    """问一次。返回 (步骤或 None, 接着对话要用的回答内容, 记录)。"""
    text, content, model, stop, a, b = (_anthropic if api['格式'] == 'anthropic' else _openai)(api, messages)
    if stop is None: raise ApiError('回答没有传完就断了')
    guess = not (a and b)                                        # 有的中转站不报 token 数，按字数往多里估
    if guess: a, b = a or 2 * len(SYSTEM + json.dumps(messages, ensure_ascii=False)), b or MAX_TOKENS // 4
    note = {'模型': model, '停止原因': stop, '输入token': a, '输出token': b, 'token数是估计的': guess, '回答': text, '花费_美元': round((a * api['价格'][0] + b * api['价格'][1]) / 1e6, 6)}
    return (parse(text) if stop == 'end_turn' else None), content, note


def parse(text):
    """从回答里取出步骤。允许外面包着 ```json。取不出来返回 None。"""
    try: steps = json.loads(text[text.index('{'):text.rindex('}') + 1])['steps']; out = [{'动作': s['action'], '对象': None if s.get('target') in ('无', '', None) else s['target']} for s in steps]
    except (ValueError, KeyError, TypeError, AttributeError): return None
    return out if all(isinstance(s['动作'], str) and isinstance(s['对象'], (str, type(None))) for s in out) else None


HINT = {'401': '密钥不对或已失效', '402': '余额不足', '403': '这个密钥没有权限', '404': '地址或模型名不对', '400': '请求被拒绝，可以试着把“限定格式”改成 json 或 否'}

if __name__ == '__main__':
    try: apis = load()
    except ApiError as e: raise SystemExit(str(e))
    if not apis: raise SystemExit('还没有填任何密钥')
    for name, api in apis.items():
        try:
            plan, _, n = ask(api, [{'role': 'user', 'content': '这是连接测试，不用管墙面。只写一步：收臂。'}])
            print(f"[{name}] {'可以用' if plan == [{'动作': '收臂', '对象': None}] else '连得上，但回答不符合格式：' + repr(n['回答'][:80])}；返回的模型名 {n['模型']}；{n['花费_美元']:.4f} 美元" + ('' if api['官方'] else '；经中转站'))
        except ApiError as e: print(f"[{name}] 不能用：{HINT.get(str(e)[5:8], '')} {e}")
