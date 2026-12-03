import json
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_bigbench_mistake_intervention import execution_audit


class BigBenchMistakeInterventionAnalysisTests(unittest.TestCase):
    def test_execution_audit_preserves_output_and_rate_limit_evidence(self):
        with tempfile.TemporaryDirectory(dir=Path("tests")) as directory:
            path = Path(directory) / "metrics.json"
            path.write_text(
                json.dumps(
                    {
                        "wall_time_seconds": 12.5,
                        "records_processed": 3,
                        "totals": {
                            "logical_calls": 4,
                            "retries": 1,
                            "failures": 0,
                            "total_tokens": 120,
                        },
                        "operations": {
                            "openai.suffix_repair": {
                                "logical_calls": 3,
                                "attempts": 4,
                                "retries": 1,
                                "successes": 3,
                                "failures": 1,
                                "input_tokens": 80,
                                "output_tokens": 40,
                                "total_tokens": 120,
                                "max_output_tokens_observed": 25,
                                "output_token_limit_hits": 1,
                                "response_statuses": {"completed": 3},
                                "incomplete_reasons": {"max_output_tokens": 1},
                                "error_types": {"RateLimitError": 1},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            audit = execution_audit(path)
            operation = audit["operations"]["openai.suffix_repair"]
            self.assertEqual(operation["rate_limit_errors"], 1)
            self.assertEqual(operation["output_token_limit_hits"], 1)
            self.assertEqual(operation["max_output_tokens_observed"], 25)
            self.assertEqual(audit["totals"]["total_tokens"], 120)


if __name__ == "__main__":
    unittest.main()

