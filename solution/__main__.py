from __future__ import annotations
import argparse, json, logging, os
from pathlib import Path
from .config import Settings
from .evaluation import evaluate
from .knowledge_base import KnowledgeBase
from .pipeline import TicketPipeline
from .schemas import Prediction
from .security import safe_view
from sentence_transformers import SentenceTransformer

def cmd_index(a):
    kb = KnowledgeBase.build(a.tickets); kb.save(Settings().index_dir); print(f"Indexed {len(kb.documents)} documents in {Settings().index_dir}")
def cmd_cache_model(a):
    settings=Settings(); target=settings.embedding_cache_dir; target.parent.mkdir(parents=True, exist_ok=True)
    model=SentenceTransformer(settings.embedding_model, device="cpu")
    model.save(str(target)); print(f"Cached {settings.embedding_model} at {target}")
def cmd_retrieval_status(a):
    p=TicketPipeline(); print(json.dumps({"mode":p.retriever.retrieval_mode,"bm25":True,"semantic_encoder_loaded":p.retriever.encoder is not None,"embedding_count":0 if p.retriever.embeddings is None else len(p.retriever.embeddings),"fusion":"weighted reciprocal-rank fusion with exact error/config boosts","bm25_weight":p.retriever.bm25_weight,"semantic_weight":p.retriever.semantic_weight,"cache_dir":str(p.settings.embedding_cache_dir)},indent=2))
def cmd_predict(a):
    pipe = TicketPipeline()
    with open(a.input, encoding="utf-8") as source, open(a.output, "w", encoding="utf-8") as target:
        for line in source:
            if not line.strip(): continue
            raw = json.loads(line)
            try: prediction = pipe.process(raw)
            except Exception as exc: prediction = pipe.fallback(raw, exc)
            target.write(prediction.model_dump_json() + "\n")
def cmd_evaluate(a):
    output, extras = evaluate(a.gold, TicketPipeline(), Settings().candidate_name)
    path = Path(a.out); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    extras_path = Path(a.additional_metrics_out)
    extras_path.parent.mkdir(parents=True, exist_ok=True)
    extras_path.write_text(json.dumps(extras, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Additional metrics written to {extras_path}")
def cmd_view(a):
    with open(a.predictions, encoding="utf-8") as f:
        pred = next((Prediction.model_validate_json(line) for line in f if line.strip() and json.loads(line).get("ticket_id") == a.ticket_id), None)
    if pred is None: raise SystemExit(f"Ticket {a.ticket_id} not found")
    print(json.dumps(safe_view(pred, a.role, a.user, a.assigned_to), indent=2))
def main():
    logging.basicConfig(level=getattr(logging, os.getenv("LOG_LEVEL", "WARNING").upper(), logging.WARNING), format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Hybrid RAG ERP support-ticket assistant"); subs = p.add_subparsers(dest="command", required=True)
    s=subs.add_parser("index"); s.add_argument("--tickets", required=True); s.set_defaults(func=cmd_index)
    s=subs.add_parser("cache-model"); s.set_defaults(func=cmd_cache_model)
    s=subs.add_parser("retrieval-status"); s.set_defaults(func=cmd_retrieval_status)
    s=subs.add_parser("predict"); s.add_argument("--input", required=True); s.add_argument("--output", required=True); s.set_defaults(func=cmd_predict)
    s=subs.add_parser("evaluate"); s.add_argument("--gold", required=True); s.add_argument("--out", required=True); s.add_argument("--additional-metrics-out", default="evaluation/additional_metrics.json"); s.set_defaults(func=cmd_evaluate)
    s=subs.add_parser("view"); s.add_argument("--predictions", required=True); s.add_argument("--ticket-id", required=True); s.add_argument("--role", required=True, choices=["client","support","functional","developer"]); s.add_argument("--user"); s.add_argument("--assigned-to"); s.set_defaults(func=cmd_view)
    a=p.parse_args(); a.func(a)
if __name__ == "__main__": main()
