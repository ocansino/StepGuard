import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.execution_metrics import ExecutionMetrics
from src.providers.openai_client import OpenAIClientWrapper


class FakeResponses:
    def __init__(self, response=None):
        self.requests = []
        self.response = response or SimpleNamespace(
            output_text="Step 1: Add the values.\nFinal answer: 4",
            status="completed",
            incomplete_details=None,
            usage=SimpleNamespace(
                input_tokens=12,
                output_tokens=8,
                total_tokens=20,
                input_tokens_details=SimpleNamespace(cached_tokens=3),
                output_tokens_details=SimpleNamespace(reasoning_tokens=2),
            ),
        )

    def create(self, **request):
        self.requests.append(request)
        return self.response


class FakeOpenAIClient:
    def __init__(self, response=None):
        self.responses = FakeResponses(response)


class OpenAIProviderMetricsTests(unittest.TestCase):
    def test_configured_reasoning_effort_omits_incompatible_temperature(self):
        fake_client = FakeOpenAIClient()
        with patch(
            "src.providers.openai_client.OpenAI",
            return_value=fake_client,
        ):
            client = OpenAIClientWrapper(
                model="gpt-5.5-2026-04-23",
                reasoning_effort="medium",
            )
            client.generate_trace(
                "What is 2 + 2?",
                temperature=0.2,
                max_output_tokens=1600,
            )

        request = fake_client.responses.requests[0]
        self.assertEqual(request["reasoning"], {"effort": "medium"})
        self.assertNotIn("temperature", request)
        self.assertEqual(request["max_output_tokens"], 1600)

    def test_task_guided_verifier_uses_compact_probability_contract(self):
        response = SimpleNamespace(
            output_text='{"p_wrong":[0.01,0.9]}',
            status="completed",
            incomplete_details=None,
            usage=SimpleNamespace(
                input_tokens=20,
                output_tokens=9,
                total_tokens=29,
                input_tokens_details=None,
                output_tokens_details=None,
            ),
        )
        with patch(
            "src.providers.openai_client.OpenAI",
            return_value=FakeOpenAIClient(response),
        ):
            client = OpenAIClientWrapper(
                model="fake-model",
                verifier_prompt_contract=(
                    "bigbench_task_guided_probability_array_v2"
                ),
            )
            judgments = client.judge_steps(
                "A self-contained problem.",
                ["First step.", "Second step."],
                task="bigbench_mistake",
                max_output_tokens=400,
            )

        self.assertEqual(
            judgments,
            [
                {"step_index": 0, "verdict": "valid", "p_wrong": 0.01},
                {"step_index": 1, "verdict": "invalid", "p_wrong": 0.9},
            ],
        )

    def test_generate_trace_records_usage_without_network_access(self):
        with tempfile.TemporaryDirectory(dir=Path("tests")) as temp_dir:
            metrics_path = Path(temp_dir) / "metrics.json"
            metrics = ExecutionMetrics(
                run_name="provider-test",
                command="generate-traces",
                output_path=metrics_path,
            )

            with patch(
                "src.providers.openai_client.OpenAI",
                return_value=FakeOpenAIClient(),
            ):
                client = OpenAIClientWrapper(
                    model="fake-model",
                    metrics=metrics,
                )
                trace, answer = client.generate_trace("What is 2 + 2?")

            metrics.finish(records_processed=1)
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            operation = payload["operations"]["openai.trace_generation"]

            self.assertIn("Final answer: 4", trace)
            self.assertEqual(answer, "4")
            self.assertEqual(operation["logical_calls"], 1)
            self.assertEqual(operation["successes"], 1)
            self.assertEqual(operation["failures"], 0)
            self.assertEqual(operation["input_tokens"], 12)
            self.assertEqual(operation["output_tokens"], 8)
            self.assertEqual(operation["total_tokens"], 20)
            self.assertEqual(operation["cached_input_tokens"], 3)
            self.assertEqual(operation["reasoning_output_tokens"], 2)
            self.assertEqual(
                operation["response_statuses"],
                {"completed": 1},
            )
            self.assertEqual(operation["incomplete_reasons"], {})
            self.assertEqual(operation["max_output_tokens_observed"], 8)
            self.assertEqual(operation["output_token_limit_hits"], 0)

    def test_incomplete_response_reason_and_limit_hit_are_recorded(self):
        response = SimpleNamespace(
            output_text="Step 1: The response was cut off",
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            usage=SimpleNamespace(
                input_tokens=12,
                output_tokens=20,
                total_tokens=32,
                input_tokens_details=None,
                output_tokens_details=None,
            ),
        )

        with tempfile.TemporaryDirectory(dir=Path("tests")) as temp_dir:
            metrics_path = Path(temp_dir) / "metrics.json"
            metrics = ExecutionMetrics(
                run_name="provider-incomplete-test",
                command="generate-traces",
                output_path=metrics_path,
            )

            with patch(
                "src.providers.openai_client.OpenAI",
                return_value=FakeOpenAIClient(response),
            ):
                client = OpenAIClientWrapper(
                    model="fake-model",
                    metrics=metrics,
                )
                client.generate_trace(
                    "What is 2 + 2?",
                    max_output_tokens=20,
                )

            metrics.finish(records_processed=1)
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            operation = payload["operations"]["openai.trace_generation"]

            self.assertEqual(
                operation["response_statuses"],
                {"incomplete": 1},
            )
            self.assertEqual(
                operation["incomplete_reasons"],
                {"max_output_tokens": 1},
            )
            self.assertEqual(operation["max_output_tokens_observed"], 20)
            self.assertEqual(operation["output_token_limit_hits"], 1)


if __name__ == "__main__":
    unittest.main()
