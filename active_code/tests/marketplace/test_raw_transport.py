import json
import httpx2
import pytest
from framework.marketplace.raw_transport_20261114 import recording_send


@pytest.mark.asyncio
async def test_raw_invalid_completion_saved_without_changing_response(tmp_path):
    request = httpx2.Request('POST', 'http://localhost/v1/chat/completions',
                            headers={'Authorization': 'Bearer secret'}, json={'model': 'local'})
    response = httpx2.Response(200, request=request, json={
        'choices': [{'finish_reason': 'length', 'message': {'content': '{"unfinished'}}],
        'usage': {'completion_tokens': 4096}})
    async def original(self, req, **kwargs):
        assert req is request
        return response
    path = tmp_path/'raw.jsonl'
    wrapped = recording_send(original, path)
    assert await wrapped(None, request) is response
    saved = json.loads(path.read_text())
    assert json.loads(saved['response'])['choices'][0]['finish_reason'] == 'length'
    assert 'secret' not in path.read_text()
    assert saved['request'] == {'model': 'local'}


@pytest.mark.asyncio
async def test_non_completion_not_logged(tmp_path):
    request = httpx2.Request('GET', 'http://localhost/v1/models')
    response = httpx2.Response(200, request=request, json={})
    async def original(self, req, **kwargs):
        return response
    path = tmp_path/'raw.jsonl'
    assert await recording_send(original, path)(None, request) is response
    assert not path.exists()
