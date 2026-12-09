import importlib
import threading
import unittest
from unittest.mock import Mock

from fastapi import Request


class AbuseProtectionTests(unittest.TestCase):
    def setUp(self):
        import app.abuse_protection as module

        self.module = importlib.reload(module)

    def request(self, content_length=None, client=("203.0.113.10", 12345)):
        headers = []

        if content_length is not None:
            headers.append(
                (b"content-length", str(content_length).encode("ascii"))
            )

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "query_string": b"",
            "headers": headers,
            "client": client,
            "server": ("127.0.0.1", 8000),
            "scheme": "http",
            "http_version": "1.1",
        }

        return Request(scope)

    def test_client_id_uses_resolved_request_client(self):
        request = self.request(client=("198.51.100.22", 12345))
        self.assertEqual(
            self.module._client_id(request),
            "198.51.100.22",
        )

    def test_large_content_length_is_rejected(self):
        request = self.request(
            content_length=self.module.MAX_REQUEST_BODY_BYTES + 1
        )
        response = self.module._check_content_length(request)
        self.assertIsNotNone(response)
        self.assertEqual(response.status_code, 413)

    def test_invalid_content_length_is_rejected(self):
        request = self.request(content_length="invalid")
        response = self.module._check_content_length(request)
        self.assertIsNotNone(response)
        self.assertEqual(response.status_code, 400)

    def test_one_active_request_per_client(self):
        client = "203.0.113.11"
        first = self.module._reserve_client(client, 100.0)
        second = self.module._reserve_client(client, 101.0)

        self.assertIsNone(first)
        self.assertEqual(second.status_code, 429)
        self.assertEqual(second.headers["retry-after"], "5")

        self.module._release_client(client)

    def test_rate_limit_blocks_ninth_request(self):
        client = "203.0.113.12"

        for index in range(self.module.RATE_LIMIT_REQUESTS):
            result = self.module._reserve_client(
                client,
                100.0 + index,
            )
            self.assertIsNone(result)
            self.module._release_client(client)

        blocked = self.module._reserve_client(client, 110.0)

        self.assertEqual(blocked.status_code, 429)
        self.assertIn("retry-after", blocked.headers)

    def test_old_requests_expire_from_window(self):
        client = "203.0.113.13"

        for index in range(self.module.RATE_LIMIT_REQUESTS):
            result = self.module._reserve_client(
                client,
                100.0 + index,
            )
            self.assertIsNone(result)
            self.module._release_client(client)

        allowed = self.module._reserve_client(
            client,
            100.0 + self.module.RATE_LIMIT_WINDOW_SECONDS + 1,
        )

        self.assertIsNone(allowed)
        self.module._release_client(client)

    def test_global_slot_is_single_capacity(self):
        first = self.module.question_gate.acquire()

        try:
            second = self.module.question_gate.acquire()
            self.assertIsNone(second)
        finally:
            self.module.question_gate.release(first)

    def test_global_slot_is_reusable_after_release(self):
        first = self.module.question_gate.acquire()
        self.module.question_gate.release(first)

        second = self.module.question_gate.acquire()

        self.assertIsNotNone(second)
        self.module.question_gate.release(second)


if __name__ == "__main__":
    unittest.main()
