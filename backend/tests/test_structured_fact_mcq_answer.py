import unittest


class TestStructuredFactMcqAnswer(unittest.TestCase):
    def test_warranty_fact_selects_matching_option(self):
        from backend.app.kb.mcq_resolver import try_structured_fact_mcq_answer

        q = (
            "What is the warranty period for Style Color Smart?\n\n"
            "Options:\n"
            "A. 1 year\n"
            "B. 2 years\n"
            "C. 4-year warranty\n\n"
            "Choose the correct option label(s) from the options above and give a brief reason."
        )
        structured_rows = [
            {
                "row_json": {
                    "product_name": "Style Color Smart",
                    "facts": {"warranty": {"duration_years": 4, "badge_text": "4-year warranty"}},
                }
            }
        ]
        out = try_structured_fact_mcq_answer(q, structured_rows)
        self.assertIsNotNone(out)
        self.assertIn("C.", out)

    def test_dilution_fact_selects_numeric_match(self):
        from backend.app.kb.mcq_resolver import try_structured_fact_mcq_answer

        q = (
            "What is the dilution ratio for Style Color Smart?\n\n"
            "Options:\n"
            "A. 10-15%\n"
            "B. 50-60 %\n"
            "C. Do not dilute\n\n"
            "Choose the correct option label(s) from the options above and give a brief reason."
        )
        structured_rows = [
            {
                "row_json": {
                    "product_name": "Style Color Smart",
                    "facts": {"dilution": "50-60 %"},
                }
            }
        ]
        out = try_structured_fact_mcq_answer(q, structured_rows)
        self.assertIsNotNone(out)
        self.assertIn("B.", out)


if __name__ == "__main__":
    unittest.main()

