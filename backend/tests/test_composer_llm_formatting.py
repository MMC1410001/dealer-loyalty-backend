"""JSON/SQL composer answers should go through LLM formatting by default."""

import unittest

from backend.services.agent_service import (
    _composer_can_shortcircuit_llm,
    _wrap_structured_sections_for_llm,
)


class TestComposerLlmFormatting(unittest.TestCase):
    def test_shortcircuit_off_by_default_for_pricing(self):
        composed = {
            "response": "| Shade | 10L |\n|---|---|\n| White | ₹100 |" * 5,
            "incomplete": [],
        }
        resolved = {"json_results": {"pricing_dpl_916030": [{"x": 1}]}}
        self.assertFalse(
            _composer_can_shortcircuit_llm(["PRICING"], composed, resolved, user_query="price of e30")
        )

    def test_shortcircuit_only_when_env_and_not_loyalty(self):
        import backend.services.agent_service as mod

        old = getattr(mod.app_settings, "COMPOSER_SHORTCIRCUIT_LLM", False)
        try:
            mod.app_settings.COMPOSER_SHORTCIRCUIT_LLM = True
            composed = {
                "response": "x" * 200,
                "incomplete": [],
            }
            resolved = {"json_results": {"rewards_916030": [{"x": 1}]}}
            self.assertTrue(
                _composer_can_shortcircuit_llm(["REWARDS"], composed, resolved, user_query="rewards for e30")
            )
            self.assertFalse(
                _composer_can_shortcircuit_llm(
                    ["REWARDS"],
                    composed,
                    resolved,
                    user_query="Colour Stars loyalty program tiers",
                )
            )
        finally:
            mod.app_settings.COMPOSER_SHORTCIRCUIT_LLM = old

    def test_structured_framing_prepended_for_json_intents(self):
        out = _wrap_structured_sections_for_llm("Pricing DPL:\n| a | b |", ["PRICING"], "what is the price")
        self.assertIn("REPLY FRAMING", out)
        self.assertIn("Pricing DPL", out)

    def test_tabular_request_skips_prose_framing(self):
        out = _wrap_structured_sections_for_llm("| a | b |", ["PRICING"], "show me prices in a table")
        self.assertIn("tabular", out.lower())
        self.assertNotIn("REPLY FRAMING (structured catalog", out)

    def test_rewards_framing_requires_base_token_total(self):
        body = "Salt Seal (20 LTR): Base benefit 120, Token 60, Total 180"
        out = _wrap_structured_sections_for_llm(body, ["REWARDS"], "reward tokens for Salt Seal")
        self.assertIn("REWARDS REPLY RULE", out)
        self.assertIn("Base benefit", out)
        self.assertIn("Token", out)
        self.assertIn("Total", out)
        self.assertIn(body, out)


if __name__ == "__main__":
    unittest.main()
