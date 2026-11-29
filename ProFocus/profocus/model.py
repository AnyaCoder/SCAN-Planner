"""JSON chat calls for perception, orchestration and decisions."""

import base64
import json
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import cv2


class Model:
    def __init__(self, url, name, key, timeout):
        self.url = url
        self.name = name
        self.key = key
        self.timeout = timeout
        local = urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")
        self.http = build_opener(ProxyHandler({})) if local else build_opener()

    def ask(self, instruction, context, *images, response_schema=None):
        content = [{"type": "text", "text": (
            "Go2 observes from close to the floor. Furniture can obscure landmarks.\n"
            + instruction + "\nReturn only the JSON object.\n"
            + json.dumps(context, ensure_ascii=False)
        )}]
        for image in images:
            _, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 87])
            content.append({
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()},
            })
        payload = {
            "model": self.name,
            "messages": [{"role": "user", "content": content if images else content[0]["text"]}],
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 1500,
            "temperature": 0,
        }
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "navigation_decision", "schema": response_schema},
            }
        request = Request(self.url, json.dumps(payload).encode(), headers={
            "Authorization": "Bearer " + self.key,
            "Content-Type": "application/json",
        })
        with self.http.open(request, timeout=self.timeout) as reply:
            choice = json.load(reply)["choices"][0]
        output = (choice["message"].get("content") or "").strip()
        if output.startswith(("```json\n", "```\n")) and output.endswith("```"):
            output = output.split("\n", 1)[1][:-3].strip()
        if not output:
            raise ValueError(f"模型没有输出 JSON，结束原因 {choice.get('finish_reason')}")
        return json.loads(output)
