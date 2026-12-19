"""Chat Completions transport with a JSON object contract."""

import json
import os
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .inputs import decode


class InvalidOutput(ValueError):
    """The response cannot be used as a structured decision."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, settings):
        self.settings = settings
        self.opener = build_opener(NoRedirect)
        self.calls = self.tokens = self.missing_usage = 0

    def usage(self):
        return dict(
            calls=self.calls,
            reported_tokens=self.tokens,
            calls_without_token_count=self.missing_usage,
        )

    def ask(self, instruction, context):
        cfg = self.settings
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)},
        ]
        body = dict(cfg["options"], model=cfg["model"], messages=messages, stream=False)
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("TRACEWEAVE_API_KEY")
        if key:
            headers["Authorization"] = "Bearer " + key
        request = Request(cfg["endpoint"], json.dumps(body).encode(), headers)
        self.calls += 1
        with self.opener.open(request, timeout=cfg["timeout"]) as response:
            result = json.load(response)
        count = (result.get("usage") or {}).get("total_tokens")
        if type(count) is int and count >= 0:
            self.tokens += count
        else:
            self.missing_usage += 1
        choice = result["choices"][0]
        if choice.get("finish_reason") not in (None, "stop"):
            raise InvalidOutput("Incomplete response")
        content = choice["message"]["content"]
        try:
            obj = decode(content)
        except (TypeError, ValueError) as exc:
            raise InvalidOutput("Expected JSON content") from exc
        if not isinstance(obj, dict):
            raise InvalidOutput("Expected one JSON object")
        return obj
