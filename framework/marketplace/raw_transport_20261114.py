"""Record local completion bodies before SDK parsing, including invalid outputs.

Headers (and therefore API credentials) are never saved. No retry, fallback,
output repair, or model parameter changes occur in this instrumentation.
"""
import json
from datetime import datetime, timezone
from functools import wraps


def recording_send(original, path):
    @wraps(original)
    async def send(self, request, *args, **kwargs):
        response = await original(self, request, *args, **kwargs)
        if request.url.path.endswith('/chat/completions') and not kwargs.get('stream', False):
            await response.aread()
            row = dict(time_utc=datetime.now(timezone.utc).isoformat(),
                       request=json.loads(request.content),
                       status_code=response.status_code, response=response.text)
            with path.open('a') as output:
                output.write(json.dumps(row, ensure_ascii=False)+'\n')
        return response
    return send


def install(path):
    import httpx2
    httpx2.AsyncClient.send = recording_send(httpx2.AsyncClient.send, path)
