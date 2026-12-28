"""Static, exact-ID vision declarations through Hermes' real routing seam."""
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import httpx

from providers import register_provider
from vibe_provider import BASE, MODEL, profile
import vibe_provider as vp


class VisionCapabilityTests(unittest.TestCase):
    def setUp(self):
        vp._catalog_cache.clear()
        register_provider(profile)

    def tearDown(self):
        vp._catalog_cache.clear()

    def capabilities(self, model):
        from agent.models_dev import get_model_capabilities
        return get_model_capabilities('mistral-vibe', model, allow_network=False)

    def route(self, model):
        from agent.image_routing import decide_image_input_mode
        return decide_image_input_mode('mistral-vibe', model, {
            'agent': {'image_input_mode': 'auto'},
            'auxiliary': {'vision': {'provider': 'auto', 'model': '', 'base_url': ''}},
        })

    def test_exact_vision_ids_reach_hermes_native_image_routing(self):
        self.assertEqual(len(profile.model_capabilities), 21)
        for model in profile.model_capabilities:
            with self.subTest(model=model):
                capabilities = self.capabilities(model)
                self.assertIsNotNone(capabilities)
                self.assertTrue(capabilities.supports_vision)
                self.assertEqual(self.route(model), 'native')

    def test_documented_api_ids_reach_native_routing(self):
        for model in ('mistral-5-0-flash', 'mistral-5-0-nano', 'mistral-large-4-0',
                      'mistral-medium-3-5'):
            with self.subTest(model=model):
                self.assertEqual(self.route(model), 'native')

    def test_undeclared_ids_remain_fail_closed(self):
        for model in ('mistral-medium', 'mistral-medium-3',
                      'mistral-medium-3.5', 'mistral-medium-2604'):
            with self.subTest(model=model):
                self.assertEqual(self.route(model), 'text')

    def test_provider_specific_and_unlisted_ids_remain_fail_closed(self):
        # In particular, do not let the shared Mistral catalog leak its IDs into
        # this account-only relay. Prefix matching would make this test fail.
        for model in ('mistral-vibe-cli-latest', 'mistral-vibe-cli-fast',
                      'mistral-vibe-cli-with-tools', 'magistral-small-latest',
                      'ministral-3-14b-25-12', 'account-only-model',
                      'mistral-5-flash-preview'):
            with self.subTest(model=model):
                self.assertEqual(self.route(model), 'text')

    def test_declarations_are_static_and_do_not_fetch_the_account_catalog(self):
        def unexpected(request):
            raise AssertionError('vision lookup must not call ' + str(request.url))
        with patch('httpx.HTTPTransport', return_value=httpx.MockTransport(unexpected)):
            self.assertEqual(self.route('mistral-5-flash'), 'native')
            self.assertEqual(self.route('mistral-vibe-cli-latest'), 'text')
        self.assertEqual(vp._catalog_cache, {})

    def test_guarded_client_transports_image_content_without_filtering(self):
        requests = []
        def fake(request):
            requests.append(request)
            if request.method == 'GET':
                return httpx.Response(200, json={'data': [
                    {'id': MODEL, 'capabilities': {'completion_chat': True, 'vision': True}},
                ]})
            return httpx.Response(200, json={
                'id': 'fake', 'object': 'chat.completion', 'created': 0, 'model': MODEL,
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'},
                             'finish_reason': 'stop'}],
            })
        content = [
            {'type': 'text', 'text': 'describe this'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='}},
        ]
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {
                'HERMES_HOME': home, 'MISTRAL_VIBE_API_KEY': 'fake-key'}), patch(
                'httpx.HTTPTransport', return_value=httpx.MockTransport(fake)):
            self.assertEqual(self.route('mistral-5-flash'), 'native')
            client = profile.create_client(base_url=BASE)
            result = client.chat.completions.create(model=MODEL, messages=[
                {'role': 'user', 'content': content},
            ])
            client.close()
        self.assertEqual(result.choices[0].message.content, 'ok')
        body = json.loads(requests[-1].content)
        self.assertEqual(body['messages'][0]['content'], content)


if __name__ == '__main__':
    unittest.main()
