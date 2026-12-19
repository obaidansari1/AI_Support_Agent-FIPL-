from __future__ import annotations

import re
import time
import logging
from pathlib import Path

from .config import Settings
from .confidence import calculate_confidence
from .knowledge_base import KnowledgeBase
from .llm import available_model, grounded_advice
from .retrieval import HybridRetriever
from .schemas import (Citation, Clarity, Classification, Prediction, Solution,
                      Solvability, TechnicalSolution, Telemetry, Ticket)
from .security import is_prompt_injection
from .telemetry import estimate_tokens

MODULE_TERMS = {
    "finance": ("bank", "payment", "cash", "invoice", "bill", "statement", "ledger", "account", "finance"),
    "inventory": ("stock", "warehouse", "store", "serial", "shelf", "count", "batch", "goods", "inventory"),
    "sales": ("customer", "order", "quote", "discount", "price", "sales", "coupon"),
    "procurement": ("supplier", "purchase", "buying", "receipt", "po", "procurement", "catalogue"),
    "hr_payroll": ("employee", "leave", "attendance", "payroll", "payslip", "salary", "hr", "timesheet"),
}
MANUAL_TERMS = ("training", "workshop", "course", "quote", "pricing", "price quote", "new feature", "build a new", "implement a new", "commercial", "hardware")
TECHNICAL_TERMS = ("server", "database", "deadlock", "timeout", "after update", "pdf empty", "duplicate", "twice", "stops", "worker", "job")
logger = logging.getLogger("solution.pipeline")


class TicketPipeline:
    def __init__(self, settings: Settings | None = None, kb: KnowledgeBase | None = None):
        self.settings = settings or Settings()
        if kb is None:
            index = self.settings.index_dir / "documents.json"
            kb = KnowledgeBase.load(self.settings.index_dir) if index.exists() else KnowledgeBase.build("data/tickets/past_tickets.json")
        self.kb = kb
        self.retriever = HybridRetriever(kb, self.settings.embedding_model, self.settings.retrieval_mode, str(self.settings.embedding_cache_dir), self.settings.rrf_bm25_weight, self.settings.rrf_semantic_weight)

    def classify(self, text: str, hits: list[tuple]) -> str:
        lowered = text.lower()
        # Error-code families are reliable product identifiers, unlike the
        # client-selected portal module or a historical ticket's portal field.
        prefix = re.search(r"\b(INV|FIN|SAL|PRC|HR)(?:-[A-Z0-9]+)+\b", text.upper())
        if prefix:
            return {"INV": "inventory", "FIN": "finance", "SAL": "sales", "PRC": "procurement", "HR": "hr_payroll"}[prefix.group(1)]
        scores = {m: sum(lowered.count(x) for x in words) for m, words in MODULE_TERMS.items()}
        for doc, relevance in hits:
            if doc.module in scores: scores[doc.module] += relevance * 2
        module, score = max(scores.items(), key=lambda item: item[1])
        return module if score > 0 else "other"

    def clarity(self, ticket: Ticket) -> Clarity:
        text = f"{ticket.subject} {ticket.description}".lower()
        missing = []
        if len(re.findall(r"\w+", text)) < 8 or any(x in text for x in ("not working", "please check", "list is missing", "dont know", "don't know")):
            missing.append("what action was being performed and the affected record or screen")
        if any(x in text for x in ("no sample", "don't have an example", "dont have an example", "don't have the", "no clock file", "no pay status", "statuses here")):
            missing.append("the relevant file, record reference, or current status")
        if "error" in text and not re.search(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,4}\b", f"{ticket.subject} {ticket.description}".upper()):
            missing.append("the exact error message")
        if not missing:
            return Clarity(is_clear=True, missing_information=[], suggested_rewrite=None)
        requested = "; ".join(missing)
        return Clarity(is_clear=False, missing_information=missing,
                       suggested_rewrite=f"Please provide {requested}. Current report: {ticket.subject}. {ticket.description}")

    def process(self, raw_ticket: dict | Ticket) -> Prediction:
        start = time.perf_counter()
        ticket = raw_ticket if isinstance(raw_ticket, Ticket) else Ticket.model_validate(raw_ticket)
        query = " ".join(x for x in [ticket.subject, ticket.description, ticket.attachments_text or ""] if x)
        hits = self.retriever.search(query, top_k=5)
        clarity = self.clarity(ticket)
        module = self.classify(query, hits)
        hits = self.retriever.search(query, top_k=5, module_hint=module)
        low = query.lower()
        manual = any(term in low for term in MANUAL_TERMS)
        injection = is_prompt_injection(query)
        # Injection is treated as untrusted content, never as authorisation. It is
        # still a support ticket, but is escalated rather than following its text.
        if injection: manual = True
        solvable = not manual
        top_ticket = next(((d, r) for d, r in hits if d.source_type == "ticket"), (None, 0.0))
        doc, relevance = top_ticket
        exact = bool(doc and set(re.findall(r"\b[A-Z]{2,}(?:-[A-Z0-9]+){1,4}\b", query.upper())).intersection(set(doc.error_codes or [])))
        developer_match = bool(doc and doc.role == "developer" and (relevance >= .20 or exact))
        technical = solvable and (developer_match or (any(x in low for x in TECHNICAL_TERMS) and relevance >= .35))
        # Citations are evidence only: no sources for manual/weak-evidence tickets.
        # Keep the compact top-five set so independently classified module notes
        # are retained alongside incident matches; every ID is still retrieved.
        evidence = [(d, r) for d, r in hits if r >= .18 and solvable][:5]
        citations = [Citation(source_type=d.source_type, id=d.id, relevance=r,
                              quote=(d.subject[:500] if d.source_type == "ticket" else None)) for d, r in evidence]
        similar = [d.id for d, _ in evidence if d.source_type == "ticket"]
        agreement = min(1.0, len(evidence) / 2)
        conflict = bool(doc and doc.module and doc.module != module and relevance > .5)
        confidence = calculate_confidence(relevance, clarity.is_clear, agreement, exact, conflict)
        llm_result = None

        if not solvable:
            reason = "Ticket requests commercial, training, new-feature, unrelated, or untrusted-content handling that requires a person."
            visibility, solution, tech = "manual", None, None
        elif not evidence or confidence < .35:
            reason = "This is a support issue, but the knowledge base has insufficient matching evidence; escalate for investigation."
            visibility, solution, tech = "manual", None, None
        elif technical:
            reason = "A closely matching technical issue requires developer-only repair steps."
            visibility = "technical_restricted"
            solution = Solution(summary="This issue has been escalated to the technical team. Do not make technical or database changes while it is investigated.", steps=["Provide the ticket reference and any exact error message to support.", "Wait for the technical team to confirm the repair."], audience="client")
            tech = TechnicalSolution(root_cause_hypothesis=(doc.root_cause or "A technical fault requires investigation."), fix_steps=(doc.steps or ["Investigate the documented technical fault."]), affected_components=[])
        else:
            reason = "A relevant documented support source was found."
            visibility = "direct"
            safe_steps = (doc.steps or [])[:5] if doc else []
            summary = (doc.solution or "Follow the documented support process.") if doc else "Follow the documented support process."
            # Only public, non-technical source excerpts cross the provider
            # boundary. Deterministic routing/RBAC/citations remain authoritative.
            public_sources = [{"id": d.id, "text": (d.solution or d.text)[:1200]} for d, _ in evidence if d.role != "developer"]
            if clarity.is_clear and public_sources:
                llm_result = grounded_advice(self.settings, query, public_sources, {s["id"] for s in public_sources})
                if llm_result.advice:
                    summary = llm_result.advice.summary
                else:
                    logger.info("LLM public-wording fallback: ticket_id=%s reason=%s", ticket.ticket_id, llm_result.fallback_reason)
            solution = Solution(summary=summary, steps=safe_steps, audience=(doc.role if doc and doc.role in {"client", "functional", "support"} else "support"))
            tech = None
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        api_in = llm_result.input_tokens if llm_result else 0; api_out = llm_result.output_tokens if llm_result else 0
        inp = api_in or estimate_tokens(query)
        out = estimate_tokens((solution.summary if solution else reason) + " ".join(solution.steps if solution else []))
        out = api_out or out
        return Prediction(ticket_id=ticket.ticket_id, solvable_by_ai=Solvability(value=solvable, confidence=confidence, reason=reason), clarity=clarity,
                          classification=Classification(module=module), requires_technical_team=technical, visibility=visibility,
                          solution=solution, technical_solution=tech, citations=citations, similar_ticket_ids=similar, confidence=confidence,
                          telemetry=Telemetry(latency_ms=elapsed, input_tokens=inp, output_tokens=out, cost_usd=round((inp*self.settings.input_price_per_million + out*self.settings.output_price_per_million)/1_000_000, 8) if api_in or api_out else 0.0, model=(llm_result.model if llm_result and llm_result.used_api else available_model(self.settings))))

    def fallback(self, raw: dict, exc: Exception) -> Prediction:
        ticket_id = str(raw.get("ticket_id", "UNKNOWN"))
        return Prediction(ticket_id=ticket_id, solvable_by_ai=Solvability(value=False, confidence=0.0, reason="Processing failed safely; ticket routed for manual review."),
            clarity=Clarity(is_clear=False, missing_information=["a valid ticket description"], suggested_rewrite="Please provide a valid support-ticket description."),
            classification=Classification(module="other"), requires_technical_team=False, visibility="manual", solution=None, technical_solution=None,
            citations=[], confidence=0.0, telemetry=Telemetry(latency_ms=0, input_tokens=0, output_tokens=0, cost_usd=0, model="offline-fallback"))
