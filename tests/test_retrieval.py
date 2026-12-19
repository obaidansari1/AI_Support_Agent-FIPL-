from solution.knowledge_base import KnowledgeBase
from solution.retrieval import HybridRetriever
def test_exact_error_code_finds_past_ticket():
    r=HybridRetriever(KnowledgeBase.build("data/tickets/past_tickets.json"), "missing-local-model").search("INV-SER-014 import refuses serial",3)
    assert any(d.id == "T-10038" for d,_ in r)
def test_known_source_ids():
    assert all(d.id.startswith(("T-","MOD-")) for d in KnowledgeBase.build("data/tickets/past_tickets.json").documents)

def test_exact_error_evidence_survives_hybrid_ranking():
    kb=KnowledgeBase.build("data/tickets/past_tickets.json")
    results=HybridRetriever(kb, "missing-local-model", "hybrid").search("FIN-BANK-014 upload fails", 5)
    assert any("FIN-BANK-014" in (d.error_codes or []) for d,_ in results)
