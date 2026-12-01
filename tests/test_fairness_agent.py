import unittest

from agents.fairness_agent import fairness_monitor_node


class FairnessMonitorTests(unittest.TestCase):
    def test_approval_gap_uses_prediction_log_field(self):
        state = {
            "fairness_metrics": {"n_predictions": 3},
            "fairness_log": [
                {"gender": "F", "prediction": "Rejected"},
                {"gender": "F", "prediction": "Approved"},
                {"gender": "M", "prediction": "Approved"},
            ],
        }

        result = fairness_monitor_node(state)

        self.assertEqual(len(result["fairness_alerts"]), 1)
        self.assertIn("50%", result["fairness_alerts"][0])


if __name__ == "__main__":
    unittest.main()
