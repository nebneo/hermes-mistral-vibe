"""Regression: NeMo Relay streaming and trace-header compatibility.

Hermes' Relay pipeline calls ``iter()`` on the completion factory result inside
a running event loop, while the auxiliary client path awaits the same result.
It also stamps W3C trace-context headers on every provider request.
"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHUNK = {
    'id': 'x', 'object': 'chat.completion.chunk', 'created': 0,
    'model': 'mistral-vibe-cli-latest',
    'choices': [{'index': 0, 'delta': {'content': 'ok'}, 'finish_reason': 'stop'}],
}
TRACEPARENT = '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01'


def sse(_request):
    return httpx.Response(
        200, headers={'content-type': 'text/event-stream'},
        content='data: ' + json.dumps(CHUNK) + '\n\ndata: [DONE]\n\n')


class RelayCompatTests(unittest.TestCase):
    def test_relay_iter_and_aux_await_both_work_in_running_loop(self):
        import vibe_provider as vp
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(sse)):
            client = vp.GuardedClient(base_url=vp.BASE)
            self.assertEqual(client.base_url, vp.BASE)

            async def run():
                relay = [c.choices[0].delta.content for c in iter(client.create(
                    model=vp.MODEL, messages=[], stream=True))]
                stream = await client.create(model=vp.MODEL, messages=[], stream=True)
                aux = [c.choices[0].delta.content async for c in stream]
                return relay, aux

            self.assertEqual(asyncio.run(run()), (['ok'], ['ok']))

    def test_trace_headers_allowed_other_headers_rejected(self):
        import vibe_provider as vp
        seen = []

        def fake(request):
            seen.append(dict(request.headers))
            return httpx.Response(200, json={
                'id': 'fake', 'object': 'chat.completion', 'created': 0,
                'model': vp.MODEL,
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'},
                             'finish_reason': 'stop'}],
            })

        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            client = vp.GuardedClient(base_url=vp.BASE)
            result = client.create(model=vp.MODEL, messages=[],
                                   extra_headers={'traceparent': TRACEPARENT})
            self.assertEqual(result.choices[0].message.content, 'ok')
            self.assertEqual(seen[0].get('traceparent'), TRACEPARENT)
            with self.assertRaisesRegex(RuntimeError, "rejected: \\['x-evil'\\]"):
                client.create(model=vp.MODEL, messages=[],
                              extra_headers={'x-evil': '1'})
            self.assertEqual(len(seen), 1)


if __name__ == '__main__':
    unittest.main()
