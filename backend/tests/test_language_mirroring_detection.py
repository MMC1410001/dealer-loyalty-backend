import unittest


class TestLanguageMirroringDetection(unittest.TestCase):
    def test_detects_devanagari_hindi(self):
        from backend.src.generation.llm_service import LLMService

        q = "क्या आप मुझे BV70 की कवरेज बता सकते हैं?"
        self.assertEqual(LLMService.detect_query_language_style(q), "devanagari_hi")

    def test_detects_romanized_hindi(self):
        from backend.src.generation.llm_service import LLMService

        q = "kya aap mujhe bv70 ki coverage bata sakte hain"
        self.assertEqual(LLMService.detect_query_language_style(q), "latin_hi")

    def test_detects_hinglish(self):
        from backend.src.generation.llm_service import LLMService

        q = "kya aap mujhe bv70 ki coverage and warranty compare karke bata sakte hain"
        self.assertEqual(LLMService.detect_query_language_style(q), "hinglish")

    def test_detects_english(self):
        from backend.src.generation.llm_service import LLMService

        q = "Can you compare BV70 coverage and warranty?"
        self.assertEqual(LLMService.detect_query_language_style(q), "english")

    def test_needs_mirroring_devanagari_query_english_response(self):
        from backend.src.generation.llm_service import LLMService

        q = "क्या फर्क है?"
        r = "Here is the difference."
        self.assertTrue(LLMService.needs_language_mirroring(q, r))

    def test_needs_mirroring_roman_query_devanagari_response(self):
        from backend.src.generation.llm_service import LLMService

        q = "kya difference hai"
        r = "यहाँ अंतर है।"
        self.assertTrue(LLMService.needs_language_mirroring(q, r))

    def test_english_query_does_not_force_mirroring_for_english_response(self):
        from backend.src.generation.llm_service import LLMService

        q = "Tell me about BV70 coverage."
        r = "Coverage is 47.5 sq ft/L for 1 coat."
        self.assertFalse(LLMService.needs_language_mirroring(q, r))

