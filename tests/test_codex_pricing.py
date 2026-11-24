import unittest

from navgpt.planner.runtimes.codex_pricing import estimate_codex_cost


class CodexPricingTests(unittest.TestCase):
    def test_user_supplied_rates(self):
        result = estimate_codex_cost({
            "input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000,
            "cache_creation_input_tokens": 1_000_000, "output_tokens": 1_000_000,
        })
        self.assertEqual(result["total_usd"], 14.6)
        self.assertEqual(result["missing_usage_fields"], [])

    def test_real_episode_and_unreported_cache_write(self):
        result = estimate_codex_cost({
            "input_tokens": 154295, "cache_read_input_tokens": 8278272,
            "output_tokens": 10338,
        })
        self.assertEqual(result["total_usd"], 1.2397972)
        self.assertEqual(result["missing_usage_fields"], ["cache_creation_input_tokens"])
        self.assertNotIn("cache_creation_input_tokens", result["cost_by_token_type_usd"])

    def test_no_usage_is_unknown(self):
        self.assertIsNone(estimate_codex_cost({})["total_usd"])

    def test_reported_zero_is_zero(self):
        self.assertEqual(estimate_codex_cost({"input_tokens": 0})["total_usd"], 0)

    def test_partial_usage_keeps_missing_output_unknown(self):
        result = estimate_codex_cost({"cache_read_input_tokens": 1000})
        self.assertEqual(result["total_usd"], .0001)
        self.assertIn("output_tokens", result["missing_usage_fields"])


if __name__ == '__main__':
    unittest.main()
