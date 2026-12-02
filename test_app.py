"""Test FastAPI routes through a real SDK client with an offline mock transport."""

import json
import unittest

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI

from app import MAX_QUESTION_LENGTH, create_app, provider_client


def completion(content: str | None) -> dict:
    return {
        "id": "local-test",
        "object": "chat.completion",
        "created": 1,
        "model": "mock-deepseek",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"},
        ],
    }


class ChatRoutesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.outbound: list[httpx.Request] = []
        self.handler = lambda request: httpx.Response(200, json=completion("  A vector is ordered.  "))
        transport = httpx.MockTransport(self.mock_provider)
        self.sdk = OpenAI(
            api_key="mock-only", base_url="https://offline.invalid/v1",
            http_client=httpx.Client(transport=transport), timeout=0.1, max_retries=0,
        )
        self.client = TestClient(create_app(self.sdk, "mock-deepseek"))
        self.addCleanup(self.sdk.close)
        self.addCleanup(self.client.close)

    def mock_provider(self, request: httpx.Request) -> httpx.Response:
        self.outbound.append(request)
        return self.handler(request)

    def ask(self) -> httpx.Response:
        return self.client.post("/chat", json={"question": "What is a vector?"})

    def verify_error(self, response: httpx.Response, expected_status: int, expected_code: str) -> None:
        self.assertEqual(response.status_code, expected_status, response.text)
        self.assertEqual(response.json()["code"], expected_code)
        self.assertEqual(set(response.json()), {"code", "message"})

    def verify_invalid(self, data: dict) -> None:
        response = self.client.post("/chat", json=data)
        self.verify_error(response, 422, "INVALID_REQUEST")
        self.assertEqual(len(self.outbound), 0)

    def test_01_health_without_provider_call(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"message": "ready"})
        self.assertEqual(self.outbound, [])

    def test_02_chat_sdk_payload_and_json_response(self) -> None:
        response = self.client.post("/chat", json={"question": "  What is a vector?  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"question": "What is a vector?", "answer": "A vector is ordered."})
        self.assertEqual(len(self.outbound), 1)
        request = self.outbound[0]
        self.assertEqual(request.url.path, "/v1/chat/completions")
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "mock-deepseek")
        self.assertEqual([message["role"] for message in payload["messages"]], ["system", "user"])
        self.assertEqual(payload["messages"][1]["content"], "What is a vector?")

    def test_03_missing_question(self) -> None:
        self.verify_invalid({})

    def test_04_whitespace_question(self) -> None:
        self.verify_invalid({"question": " \t\n"})

    def test_05_over_limit_question(self) -> None:
        self.verify_invalid({"question": "x" * (MAX_QUESTION_LENGTH + 1)})

    def test_06_non_string_question(self) -> None:
        self.verify_invalid({"question": 123})

    def test_07_unexpected_fields(self) -> None:
        self.verify_invalid({"question": "Some question", "extra": "extra"})

    def test_08_malformed_json(self) -> None:
        response = self.client.post("/chat", content=b"{", headers={"Content-Type": "application/json"})
        self.verify_error(response, 422, "INVALID_REQUEST")
        self.assertEqual(self.outbound, [])

    def test_09_missing_choices(self) -> None:
        upstream = dict(completion("Test"), choices=[])
        self.handler = lambda request: httpx.Response(200, json=upstream)
        self.verify_error(self.ask(), 502, "EMPTY_MODEL_RESPONSE")

    def test_10_missing_content(self) -> None:
        self.handler = lambda request: httpx.Response(200, json=completion(None))
        self.verify_error(self.ask(), 502, "EMPTY_MODEL_RESPONSE")

    def test_11_blank_content(self) -> None:
        self.handler = lambda request: httpx.Response(200, json=completion(" \n\t "))
        self.verify_error(self.ask(), 502, "EMPTY_MODEL_RESPONSE")

    def test_12_timeout_without_retry(self) -> None:
        def time_out(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("offline timeout", request=request)

        self.handler = time_out
        self.verify_error(self.ask(), 504, "MODEL_TIMEOUT")
        self.assertEqual(len(self.outbound), 1)

    def test_13_provider_rate_limit(self) -> None:
        self.handler = lambda request: httpx.Response(429, json={"error": {"message": "offline rate limit"}})
        self.verify_error(self.ask(), 503, "MODEL_RATE_LIMITED")
        self.assertEqual(len(self.outbound), 1)

    def test_14_provider_server_error(self) -> None:
        self.handler = lambda request: httpx.Response(500, json={"error": {"message": "private upstream details"}})
        response = self.ask()
        self.verify_error(response, 502, "MODEL_UNAVAILABLE")
        self.assertNotIn("private upstream details", response.text)

    def test_15_malformed_provider_json(self) -> None:
        self.handler = lambda request: httpx.Response(200, text="{", headers={"Content-Type": "application/json"})
        self.verify_error(self.ask(), 502, "INVALID_MODEL_RESPONSE")

    def test_16_provider_connection_error(self) -> None:
        def unreachable(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline connection error", request=request)

        self.handler = unreachable
        self.verify_error(self.ask(), 502, "MODEL_UNAVAILABLE")


class CSVAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.arguments = '{"column":"price"}'
        self.tool_name = "summarize_column"
        self.csv = "price,label\n2,secret-row\n8,b\n,c"
        self.sdk = OpenAI(api_key="mock-only", base_url="https://offline.invalid",
                          http_client=httpx.Client(transport=httpx.MockTransport(self.provider)), max_retries=0)
        self.api = TestClient(create_app(self.sdk, "mock-model"))
        self.addCleanup(self.api.close)
        self.addCleanup(self.sdk.close)

    def provider(self, request):
        payload = json.loads(request.content)
        self.requests.append(payload)
        reply = completion("The mean is 5.")
        if len(self.requests) == 1:
            reply["choices"][0]["message"] = {"role": "assistant", "content": None, "reasoning_content": "choose",
                "tool_calls": [{"type": "function", "id": "call_01",
                                "function": {"name": self.tool_name, "arguments": self.arguments}}]}
            reply["choices"][0]["finish_reason"] = "tool_calls"
        return httpx.Response(200, json=reply)

    def analyze(self):
        return self.api.post("/analyze", json={"question": "Summarize price.", "csv_text": self.csv})

    def test_real_sdk_tool_roundtrip(self):
        response = self.analyze()
        self.assertEqual(response.status_code, 200, response.text)
        stats = response.json()["statistics"]
        self.assertEqual(stats, {"column": "price", "count": 2, "missing": 1, "mean": 5., "minimum": 2., "maximum": 8.})
        self.assertEqual(len(self.requests), 2)
        turns = self.requests[1]["messages"]
        self.assertEqual(turns[-2]["tool_calls"][0]["id"], turns[-1]["tool_call_id"])
        self.assertEqual(turns[-2]["reasoning_content"], "choose")
        self.assertEqual(json.loads(turns[-1]["content"]), stats)
        self.assertNotIn("secret-row", json.dumps(self.requests))
        self.assertTrue(response.headers.get("X-Request-ID"))

    def test_unknown_tool_is_not_executed(self):
        self.tool_name = "unregistered"
        self.assertEqual(self.analyze().json()["code"], "INVALID_TOOL_CALL")
        self.assertEqual(len(self.requests), 1)

    def test_malformed_arguments(self):
        self.arguments = "{"
        self.assertEqual(self.analyze().json()["code"], "INVALID_TOOL_CALL")

    def test_unknown_column(self):
        self.arguments = '{"column":"missing"}'
        self.assertEqual(self.analyze().json()["code"], "INVALID_TOOL_CALL")

    def test_malformed_and_oversized_csv(self):
        for csv in ["price,price\n1,2", "price\n1,2", "price\n" + "1\n" * 201]:
            self.csv = csv
            self.assertEqual(self.analyze().status_code, 422)
        self.assertEqual(self.requests, [])

    def test_invalid_numeric_data_stops_after_selection(self):
        self.csv = "price,label\nNaN,x"
        self.assertEqual(self.analyze().json()["code"], "INVALID_CSV")
        self.assertEqual(len(self.requests), 1)

    def test_request_log_omits_payload(self):
        with self.assertLogs("qa_service", level="INFO") as log:
            self.analyze()
        self.assertIn("status=200", log.output[-1])
        self.assertNotIn("secret-row", str(log.output))
        self.assertNotIn("Summarize price", str(log.output))

    def test_retry_budget_is_one(self):
        attempts = []

        def unavailable(request):
            attempts.append(request.url.path)
            return httpx.Response(503, headers={"retry-after-ms": "1"}, json={"error": {"message": "unavailable"}})

        transport = httpx.Client(transport=httpx.MockTransport(unavailable))
        with provider_client("mock-only", transport) as sdk, TestClient(create_app(sdk, "offline")) as api:
            self.assertEqual(api.post("/chat", json={"question": "Hello"}).status_code, 502)
        self.assertEqual(len(attempts), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
