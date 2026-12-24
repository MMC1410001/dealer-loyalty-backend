"""Warranty summary vs detail query detection."""

from backend.app.warranty_query import (
    rag_warranty_chunk_is_schedule_table,
    warranty_query_summary_only,
    warranty_query_wants_schedule_detail,
)


def test_simple_warranty_is_summary_only() -> None:
    assert warranty_query_summary_only("give bv70 warranty", explicit_warranty=True)
    assert warranty_query_summary_only("what is the warranty for salt seal", explicit_warranty=True)
    assert not warranty_query_wants_schedule_detail("give bv70 warranty")


def test_replacement_cost_is_detail() -> None:
    assert warranty_query_wants_schedule_detail("bv70 replacement cost schedule by year")
    assert not warranty_query_summary_only(
        "bv70 replacement cost schedule by year", explicit_warranty=True
    )


def test_rag_schedule_chunk_detected() -> None:
    text = (
        "Warranty Replacement Cost Schedule. The percentage of replacement cost borne "
        "by the company depends on the topcoat: E50 TOPCOAT E70 TOPCOAT. Years 0-1 100% 11-12 0%"
    )
    assert rag_warranty_chunk_is_schedule_table(text)


def test_rag_headline_chunk_not_schedule() -> None:
    text = "Acme Paints BV70 offers a warranty of up to 12 years subject to application guidelines."
    assert not rag_warranty_chunk_is_schedule_table(text)
