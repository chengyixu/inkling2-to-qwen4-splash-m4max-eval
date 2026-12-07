"""Check the running local Inkling endpoint with a tool round trip and an image."""
import argparse
import base64
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw


def verify(url, model, key, *, gateway=False):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key

    def chat(messages, **kwargs):
        body = {'messages': messages, 'temperature': 0, 'max_tokens': 384, 'model': model, **kwargs}
        req = Request(url + '/v1/chat/completions', json.dumps(body).encode(), headers)
        with urlopen(req, timeout=180) as response:
            return json.load(response)['choices'][0]['message']

    available = json.load(urlopen(Request(url + '/v1/models', headers=headers), timeout=10))
    ids = [item['id'] for item in available['data']]
    if gateway:
        if model not in ids or any(i.startswith('hauhaucs-35b-local-262k/') for i in ids):
            raise RuntimeError('Gateway does not expose the expected local model selection')
        ids = [i for i in ids if i.startswith('inkling-local/')]
    if ids != [model]:
        raise RuntimeError(f'Expected one model, got {ids}')
    task = [{'role': 'user', 'content': 'Look up the shelf code for item 417 using the lookup tool. Then give me the code.'}]
    tool = {'type': 'function', 'function': {'name': 'lookup', 'description': 'Look up the shelf code for an item.',
            'parameters': {'type': 'object', 'properties': {'item_id': {'type': 'integer'}}, 'required': ['item_id']}}}
    message = chat(task, tools=[tool]); call = message['tool_calls'][0]
    assert call['function']['name'] == 'lookup' and json.loads(call['function']['arguments']) == {'item_id': 417}, message
    answer = chat(task + [message, {'role': 'tool', 'tool_call_id': call['id'], 'content': 'Shelf code: SABLE-719.'}], tools=[tool])
    assert 'SABLE-719' in answer['content'], answer
    img = Image.new('RGB', (192,192), 'white'); draw = ImageDraw.Draw(img)
    draw.rectangle((16,16,176,176), fill='blue'); stream = io.BytesIO(); img.save(stream, format='PNG')
    data = base64.b64encode(stream.getvalue()).decode('ascii')
    reply = chat([{'role': 'user', 'content': [{'type':'image_url','image_url':{'url':'data:image/png;base64,'+data}},
            {'type':'text','text':'Name the color of the large square with one word.'}]}])
    assert 'blue' in reply['content'].lower(), reply
    return {'model_ids': ids, 'tool_call': call['function'], 'tool_response': answer['content'], 'vision_response': reply['content']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:7871')
    parser.add_argument('--model', default='inkling-mini-uncensored')
    parser.add_argument('--key-file', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.url, args.model, args.key_file.read_text().strip() if args.key_file else ''), indent=2))
