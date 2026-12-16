from src.evaluation import HallucinationAuditor


def test_citation_parser_handles_multiple_documents_and_visual_locations():
    auditor = HallucinationAuditor()
    citations = auditor.extract_citations(
        "Result [Doc: first.pdf, Page 2; Doc: second.docx, Embedded image 1]."
    )
    assert citations == [
        "first.pdf, Page 2",
        "second.docx, Embedded image 1",
    ]


def test_citation_validator_flags_missing_or_wrong_source_locations():
    auditor = HallucinationAuditor()
    chunks = [{"doc_name": "paper.pdf", "source_location": "Page 4", "text": "Evidence."}]
    result = auditor.validate_citations(
        ["paper.pdf, Page 4", "paper.pdf, Page 5"], chunks
    )
    assert result["status"] == "invalid"
    assert result["valid_count"] == 1
    assert result["invalid_citations"] == ["paper.pdf, Page 5"]


def test_citation_coverage_detects_uncited_claim_sentences():
    auditor = HallucinationAuditor()
    result = auditor.citation_coverage(
        "The paper uses reciprocal rank fusion. [Doc: paper.pdf, Page 4] "
        "It reports a separate unrelated claim without a source."
    )
    assert result["claim_sentence_count"] == 2
    assert result["cited_claim_sentence_count"] == 1
    assert result["coverage_percent"] == 50.0
