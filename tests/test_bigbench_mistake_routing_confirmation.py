from __future__ import annotations

import unittest

from scripts.bigbench_mistake import SOURCE_TASKS
from scripts.prepare_bigbench_mistake_routing_confirmation import (
    select_reserve_records,
)


class BigBenchMistakeRoutingConfirmationTests(unittest.TestCase):
    def test_selection_is_disjoint_balanced_and_deterministic(self) -> None:
        prepared = {}
        excluded = set()
        for task in SOURCE_TASKS:
            rows = []
            for index in range(8):
                record_id = f"bigbench_mistake:{task}:{index:04d}"
                rows.append({"id": record_id})
                if index < 2:
                    excluded.add(record_id)
            prepared[task] = rows

        first = select_reserve_records(
            prepared_by_task=prepared,
            excluded_ids=excluded,
            seed=123,
            per_task=3,
        )
        second = select_reserve_records(
            prepared_by_task=prepared,
            excluded_ids=excluded,
            seed=123,
            per_task=3,
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 9)
        self.assertTrue({row["id"] for row in first}.isdisjoint(excluded))
        for task in SOURCE_TASKS:
            self.assertEqual(
                sum(f":{task}:" in row["id"] for row in first),
                3,
            )


if __name__ == "__main__":
    unittest.main()

