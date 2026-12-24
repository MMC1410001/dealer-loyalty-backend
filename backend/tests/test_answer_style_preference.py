import unittest

from backend.app.memory import (
    ANSWER_STYLE_DETAILED,
    ANSWER_STYLE_SHORT,
    detect_answer_style_preference,
    resolve_answer_style_preference,
)


class TestAnswerStylePreference(unittest.TestCase):
    def test_detect_short(self):
        self.assertEqual(detect_answer_style_preference("give short answers"), ANSWER_STYLE_SHORT)
        self.assertEqual(detect_answer_style_preference("keep it brief please"), ANSWER_STYLE_SHORT)

    def test_detect_detailed_overrides_stored_short(self):
        self.assertEqual(
            detect_answer_style_preference("explain in detail"),
            ANSWER_STYLE_DETAILED,
        )
        self.assertEqual(
            resolve_answer_style_preference("explain in detail", ANSWER_STYLE_SHORT),
            ANSWER_STYLE_DETAILED,
        )

    def test_resolve_uses_stored_when_query_silent(self):
        self.assertEqual(
            resolve_answer_style_preference("warranty for total 2k", ANSWER_STYLE_SHORT),
            ANSWER_STYLE_SHORT,
        )


if __name__ == "__main__":
    unittest.main()
