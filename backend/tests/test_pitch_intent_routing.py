"""Pitch queries must not be hijacked by SHADES_BASES from product names like Color Smart."""
import unittest

from backend.app.router import detect_intents_rule, route
from backend.app.memory import ConversationState
from backend.app.answer.composer import compose


class TestPitchIntentRouting(unittest.TestCase):
    def test_pitch_color_smart_not_shades_bases_first(self):
        q = "help me pitch color smart to a dealer in a short crisp speech"
        intents = detect_intents_rule(q)
        self.assertIn("PITCH", intents)
        self.assertNotIn("SHADES_BASES", intents)
        self.assertEqual(intents[0], "PITCH")

    def test_pitch_composer_leads_with_flipbook_features(self):
        q = "help me pitch color smart to a dealer in a short crisp speech"
        state = ConversationState()
        state, res = route(q, state)
        composed = compose(res, state)
        text = "\n".join(composed.get("sections", []))
        self.assertIn("PITCH — product features", text)
        self.assertIn("Features:", text)
        self.assertNotIn("Shades/Bases (COLOR SMART)", text)


if __name__ == "__main__":
    unittest.main()
