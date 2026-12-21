import unittest
from unittest.mock import Mock

from retrain import dag, exceeds_limit


class Workflow(unittest.TestCase):
    def test_graph(self):
        self.assertEqual(dag.schedule_interval, "@daily")
        self.assertEqual(
            [x.task_id for x in dag.topological_sort()],
            [
                "prepare",
                "bootstrap",
                "drift_sensor",
                "drift_above_limit",
                "train",
                "validation_passed",
                "stage",
                "replay",
                "decide",
            ],
        )
        self.assertEqual(dag.get_task("train").upstream_task_ids, {"drift_above_limit"})
        self.assertEqual(dag.get_task("stage").upstream_task_ids, {"validation_passed"})

    def test_boundary(self):
        ti = Mock()
        ti.xcom_pull.return_value = {"ks": 0.2, "limit": 0.2}
        self.assertFalse(exceeds_limit(ti))
