"""Regression: path stripping must not collapse newlines (GFM / headings / lists)."""

import unittest
from unittest.mock import MagicMock, patch

from backend.src.generation.llm_service import LLMService


class TestStripPathsPreservesMarkdown(unittest.TestCase):
    def test_blank_lines_between_paragraphs_preserved(self):
        raw = "First paragraph.\n\nSecond paragraph."
        out = LLMService._strip_paths_from_response(raw)
        self.assertIn("\n\n", out)
        self.assertEqual(out, raw)

    def test_heading_blank_line_body_preserved(self):
        raw = "## Warranty coverage\n\nThe warranty period depends on the system."
        out = LLMService._strip_paths_from_response(raw)
        self.assertIn("## Warranty coverage\n\nThe", out)

    def test_list_after_blank_line_preserved(self):
        raw = "Certifications include:\n\n- **E10**\n- **E20**"
        out = LLMService._strip_paths_from_response(raw)
        self.assertIn(":\n\n- ", out)

    def test_horizontal_space_collapsed_per_line(self):
        raw = "Hello    world\n\nNext  line"
        out = LLMService._strip_paths_from_response(raw)
        self.assertIn("Hello world", out)
        self.assertIn("\n\n", out)

    def test_windows_path_removed_without_nuking_newlines(self):
        raw = "See c:\\Users\\x\\file.pdf for details.\n\n- Point one"
        out = LLMService._strip_paths_from_response(raw)
        self.assertNotIn("c:\\Users", out.lower())
        self.assertIn("\n\n- Point one", out)

    def test_coverage_uom_slash_units_preserved(self):
        raw = (
            "**Estimated Coverage:** 2-2.5 sq. ft/kg for 1 coat "
            "(or 0.65-0.84 sq.m/kg for 1 coat)."
        )
        out = LLMService._strip_paths_from_response(raw)
        self.assertIn("sq. ft/kg", out)
        self.assertIn("sq.m/kg", out)

    def test_coverage_sqft_per_litre_preserved(self):
        raw = "Coverage is 130-150 sq ft/L for 2 coats and 55-60 sq.ft/L."
        out = LLMService._strip_paths_from_response(raw)
        self.assertIn("sq ft/L", out)
        self.assertIn("sq.ft/L", out)

    def test_repo_path_still_stripped(self):
        raw = "See backend/app/foo.py for details."
        out = LLMService._strip_paths_from_response(raw)
        self.assertNotIn("backend/app", out)
        self.assertIn("See", out)

    def test_full_llm_pipeline_preserves_t25_coverage_units(self):
        raw = (
            "The coverage for **Acme Paints Prime T 25** is as follows:\n"
            "* **Estimated Coverage:** 2-2.5 sq. ft/kg for 1 coat "
            "(or 0.18-0.23 sq.m/kg for 1 coat). **Note:** Actual coverage may vary."
        )
        text = LLMService._strip_paths_from_response(raw)
        text = LLMService._normalize_markdown_format(text)
        self.assertIn("sq. ft/kg", text)
        self.assertIn("sq.m/kg", text)

    def test_coverage_label_value_merged_not_nested(self):
        raw = (
            "The coverage for **Acme Paints Prime T25 Exterior Scratch Wall Finish Texture** is as follows:\n\n"
            "- **Estimated Coverage:**\n"
            "- 2-2.5 sq. ft/kg (for 1 coat)\n"
            "- 0.18-0.23 sq.m/kg (for 1 coat)\n\n"
            "**Note:** Actual coverage may vary."
        )
        out = LLMService._normalize_markdown_format(LLMService._strip_paths_from_response(raw))
        self.assertIn("- **Estimated Coverage:** 2-2.5 sq. ft/kg (for 1 coat)", out)
        self.assertIn("(or 0.18-0.23 sq.m/kg (for 1 coat)", out)
        self.assertNotIn("  - 2-2.5", out)
        self.assertNotIn("****", out)

    def test_coverage_label_plain_continuation_merged(self):
        raw = (
            "* **Estimated Coverage:**\n"
            "  2-2.5 sq. ft/kg (for 1 coat) (or 0.18-0.23 sq.m/kg for 1 coat).\n\n"
            "**Note:** Actual coverage may vary."
        )
        out = LLMService._normalize_markdown_format(LLMService._strip_paths_from_response(raw))
        self.assertIn("- **Estimated Coverage:** 2-2.5 sq. ft/kg", out)
        self.assertNotIn("****", out)
        self.assertIn("**Note:** Actual coverage may vary.", out)


class TestNormalizeMarkdownTableContinuation(unittest.TestCase):
    """0e merge must not glue a full following table row into an incomplete row (column shift)."""

    def test_does_not_merge_next_row_with_multiple_cells(self):
        md = (
            "| PRODUCT NAME | KEY FEATURES | COVERAGE | DILUTION | WARRANTY |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Prime E 10 | Premium whiteness, opacity\n"
            "| 80–100 (1 coat) | Standard water thinning | Best for masonry | — |\n"
        )
        out = LLMService._normalize_markdown_format(md)
        self.assertIn("| Prime E 10 | Premium whiteness, opacity |", out)
        self.assertIn("| 80–100 (1 coat) | Standard water thinning | Best for masonry | — |", out)
        self.assertNotIn("opacity\n| 80", out.replace("\r\n", "\n"))

    def test_does_not_merge_coverage_fragment_starting_with_digit(self):
        md = (
            "| A | B\n"
            "| 80-100 sq ft/L | 40% water | 3 yr |\n"
        )
        out = LLMService._normalize_markdown_format(md)
        self.assertIn("| A | B |", out)
        self.assertIn("| 80-100 sq ft/L | 40% water | 3 yr |", out)

    def test_still_merges_prose_continuation_without_pipes(self):
        md = (
            "| SKU | Long description that continues\n"
            "| on the next line without extra cells\n"
        )
        out = LLMService._normalize_markdown_format(md)
        self.assertIn("continues", out)
        self.assertIn("on the next line", out)
        self.assertNotIn("\n| on the next line", out)


class TestMarkdownAudit(unittest.TestCase):
    def test_detects_inline_list_after_colon(self):
        from backend.src.evaluation.markdown_audit import audit_assistant_markdown

        bad = "The SKUs include: - **A** and - **B**"
        r = audit_assistant_markdown(bad)
        codes = {i.code for i in r.warnings}
        self.assertIn("inline_list_after_colon", codes)

    def test_clean_markdown_no_warnings(self):
        from backend.src.evaluation.markdown_audit import audit_assistant_markdown

        good = "## Title\n\nBody here.\n\n- One\n- Two\n"
        r = audit_assistant_markdown(good)
        self.assertEqual(r.warnings, [])


class TestNormalizeMarkdownBulletsAndBold(unittest.TestCase):
    def test_trims_trailing_space_inside_bold(self):
        raw = "1. **Plaster Curing: ** New masonry must cure."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("**Plaster Curing:**", out)
        self.assertNotIn("**Plaster Curing: **", out)

    def test_key_features_subbullets_are_indented(self):
        raw = "\n".join(
            [
                "- Key Features",
                "- **Washability**: Tested for 5000+ washes",
                "- **Low VOC**: Safer indoors",
                "",
                "Next section.",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("- Key Features", out)
        self.assertIn("  - **Washability**: Tested for 5000+ washes", out)
        self.assertIn("  - **Low VOC**: Safer indoors", out)

    def test_crlf_normalized_to_lf(self):
        raw = "## Title\r\n\r\nLine one.\r\nLine two."
        out = LLMService._normalize_markdown_format(raw)
        self.assertNotIn("\r", out)
        self.assertIn("## Title\n\n", out)

    def test_inline_asterisk_list_after_colon_split(self):
        raw = "Items include: * **Alpha** and more."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("include:\n\n- **Alpha**", out)

    def test_pricing_dpl_header_nests_pack_lines(self):
        raw = "\n".join(
            [
                "## Calista Ever Stay",
                "",
                "- **Pricing (DPL) for White:**",
                "- **1L:** ₹223",
                "- **4L:** ₹864",
                "",
                "## Next",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("- **Pricing (DPL) for White:**", out)
        self.assertIn("  - **1L:** ₹223", out)
        self.assertIn("  - **4L:** ₹864", out)

    def test_dilution_header_nests_instruction_lines(self):
        raw = "\n".join(
            [
                "- **Dilution:**",
                "- Avoid using chlorinated water.",
                "- Thinned paint must be used within pot life.",
                "",
                "- **Sequence:**",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("- **Dilution:**", out)
        self.assertIn("  - Avoid using chlorinated water.", out)
        self.assertIn("  - Thinned paint must be used within pot life.", out)
        self.assertIn("- **Sequence:**", out)

    def test_ordered_plus_bullet_marker_collapses_to_unordered(self):
        raw = "Pre-checks:\n\n1. • Temperature should be 10–35°C.\n\n- **Next:** done."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("- Temperature should be 10–35°C.", out)
        self.assertNotIn("1. •", out)

    def test_glued_currency_bold_gets_space_before_opening(self):
        raw = "Dealer can earn approximately**₹1,260 + 2L free paint** per bucket."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("approximately **₹1,260 + 2L free paint**", out)

    def test_technical_specifications_header_nests_detail_bullets(self):
        raw = "\n".join(
            [
                "- **Key Features**",
                "  - **Warranty:** 7 years",
                "",
                "- **Technical Specifications:**",
                "- **Coverage:** 50–60 sq ft/L for 2 coats.",
                "- **Finish:** Soft Sheen.",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("- **Technical Specifications:**", out)
        self.assertIn("  - **Coverage:** 50–60 sq ft/L for 2 coats.", out)
        self.assertIn("  - **Finish:** Soft Sheen.", out)


class TestNormalizeMarkdownOrphanTableLines(unittest.TestCase):
    def test_orphan_continuation_line_is_merged_into_previous_row(self):
        raw = "\n".join(
            [
                "| Feature | Value |",
                "| --- | --- |",
                "| Coverage | Surface ke hisaab se vary karta hai. |",
                "130-150 (2 coats ke liye).",
                "| Finish | Matt |",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("Surface ke hisaab se vary karta hai. 130-150 (2 coats ke liye).", out)
        self.assertIn("| Finish | Matt |", out)


class TestNormalizeMarkdownMissingSpaceBeforeBold(unittest.TestCase):
    def test_inserts_space_before_bold_when_glued(self):
        raw = "AapkoE**50** lagana chahiye. Yeh hai**Premium** finish."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("AapkoE **50**", out)
        self.assertIn("hai **Premium**", out)

    def test_repairs_broken_hinglish_alt_bold_and_adds_coverage_units(self):
        raw = "- **Coverage:** Iska estimated forced coverage **47.5 (ya **4.41) hai ek coat ke liye."
        out = LLMService._normalize_markdown_format(raw)
        self.assertNotIn("**47.5 (ya **4.41)", out)
        self.assertIn("sq ft/L", out)
        self.assertIn("sq m/L", out)

    def test_dilution_zero_gets_percent_unit(self):
        raw = "- **Dilution:** Isse bina kisi dilution (0 dilution) ke apply kiya jata hai."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("0% dilution", out)


class TestWebSupplementInstructionInjection(unittest.TestCase):
    @patch("langchain_google_genai.ChatGoogleGenerativeAI")
    def test_web_doc_type_adds_web_instructions(self, _mock_gemini):
        from types import SimpleNamespace
        from backend.src.generation.llm_service import LLMService

        _mock_gemini.return_value = MagicMock()
        svc = LLMService()
        chunks = [
            SimpleNamespace(
                chunk_id="web_competitor_supplement",
                text="Competitor / industry web results...",
                score=0.9,
                product_name="Web — competitor sites",
                document_type="web",
                page_number=0,
                access_level="public",
                product_family="unknown",
                version="1.0",
                file_name="",
            )
        ]
        prep = svc._build_rag_generation_prep(
            query="Who competes with Everwash?",
            context_chunks=chunks,
            retrieval_confidence=0.8,
            query_type="comparison",
            conversation_history=None,
            comparison_products=None,
            max_output_tokens=256,
        )
        self.assertIn("WEB SUPPLEMENT", prep["prompt"])


class TestNormalizeMarkdownAutolinkUrls(unittest.TestCase):
    def test_wraps_bare_url_in_angle_brackets(self):
        raw = "See https://example.com/page for details."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("<https://example.com/page>", out)

    def test_does_not_break_markdown_link_dest(self):
        raw = "Go to [Example](https://example.com/page) please."
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("[Example](https://example.com/page)", out)


class TestNormalizeMarkdownDoesNotMergePricingHeadingIntoTable(unittest.TestCase):
    def test_pricing_heading_not_glued_to_last_row(self):
        raw = "\n".join(
            [
                "Pricing DPL (EVER CLEAR):",
                "",
                "| Shade / Base | 1L |",
                "| --- | --- |",
                "| Calista Ever Clear — 9999 - Clear | ₹287 |",
                "Pricing MRP (EVER CLEAR):",
                "",
                "| Shade / Base | 1L |",
                "| --- | --- |",
                "| Calista Ever Clear — EC 1 | ₹560 |",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("| Calista Ever Clear — 9999 - Clear | ₹287 |", out)
        self.assertIn("\nPricing MRP (EVER CLEAR):\n", out.replace("\r\n", "\n"))
        self.assertNotIn("Clear Pricing MRP", out)


class TestNormalizeMarkdownTrimsTrailingEmptyTableCells(unittest.TestCase):
    def test_trims_trailing_empty_cell_in_separator_row(self):
        raw = "\n".join(
            [
                "| A | B |",
                "|---|---||",
                "| 1 | 2 |",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("| A | B |", out)
        self.assertIn("| --- | --- |", out)
        self.assertNotIn("||", out)


class TestNormalizeMarkdownWebSnippetBulletsAndHeadings(unittest.TestCase):
    def test_indents_subbullets_and_restores_headings(self):
        raw = "\n".join(
            [
                "Rival Paints (rivalpaints.com)",
                "• **Product Variants and Finishes**",
                "• **Apcolite Premium Emulsion:** Details here. [Technical Sheet](https://example.com)Coverage and Performance",
                "• **Warranty:** Something.warranty.Pricing and Packaging",
                "• **Pack Sizes:** 1L 4L",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        # unicode bullets normalized + nesting applied
        self.assertIn("- **Product Variants and Finishes**", out)
        self.assertIn("  - **Apcolite Premium Emulsion:**", out)
        # heading breaks restored
        self.assertIn("**Coverage and Performance**", out)
        self.assertIn("**Pricing and Packaging**", out)


class TestNormalizeMarkdownBrandBulletHierarchy(unittest.TestCase):
    def test_keeps_brand_headers_as_top_level_siblings(self):
        raw = "\n".join(
            [
                "- **Rival Paints:**",
                "- AP Professional Exterior Wall Primer",
                "- TruCare Exterior Wall Primer",
                "- **Berger:**",
                "- Platina WC Exterior Primer White (25 Ltr pack size mein uplabdha)",
                "- **Nerolac / Akzo (Dulux):**",
                "- Dulux Professional Exterior Sealer E900 (20 Ltrs pack size mein uplabdha)",
                "- **Indigo Paints:**",
                "- Indigo ke paas bhi exterior solutions uplabdha hain.",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("- **Rival Paints:**", out)
        self.assertIn("  - AP Professional Exterior Wall Primer", out)
        self.assertIn("  - TruCare Exterior Wall Primer", out)
        self.assertIn("- **Berger:**", out)
        self.assertIn("  - Platina WC Exterior Primer White (25 Ltr pack size mein uplabdha)", out)
        self.assertIn("- **Nerolac / Akzo (Dulux):**", out)
        self.assertIn("  - Dulux Professional Exterior Sealer E900 (20 Ltrs pack size mein uplabdha)", out)
        self.assertIn("- **Indigo Paints:**", out)
        self.assertIn("  - Indigo ke paas bhi exterior solutions uplabdha hain.", out)
        self.assertNotIn("  - **Berger:**", out)
        self.assertNotIn("  - **Nerolac / Akzo (Dulux):**", out)


class TestNormalizeMarkdownColonListToBullets(unittest.TestCase):
    def test_converts_bare_lines_after_colon_to_bullets(self):
        raw = "\n".join(
            [
                "Warranty with Topcoats",
                "The warranty is applicable with these topcoats:",
                "One True Vision",
                "One True Life",
                "One True Look",
                "",
                "Surface Preparation Steps",
            ]
        )
        out = LLMService._normalize_markdown_format(raw)
        self.assertIn("The warranty is applicable with these topcoats:", out)
        self.assertIn("- One True Vision", out)
        self.assertIn("- One True Life", out)
        self.assertIn("- One True Look", out)
