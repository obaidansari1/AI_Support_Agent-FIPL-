from solution.pipeline import TicketPipeline
def ticket(desc): return {"ticket_id":"T-90003","created_at":"2026-01-01T00:00:00Z","client_id":"C-1","subject":"Help","description":desc}
def test_unclear_rewrite():
    p=TicketPipeline().process(ticket("System not working please check")); assert not p.clarity.is_clear and p.clarity.suggested_rewrite
def test_manual_training():
    p=TicketPipeline().process(ticket("Please arrange training workshop and send a price quote")); assert not p.solvable_by_ai.value and p.visibility == "manual"
def test_unknown_ticket_produces_prediction(): assert TicketPipeline().process(ticket("A planetary accounting screen behaves unusually")).ticket_id == "T-90003"
