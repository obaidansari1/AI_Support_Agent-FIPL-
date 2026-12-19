from __future__ import annotations
import json
from pathlib import Path
from .pipeline import TicketPipeline
def f1(gold, predicted):
    tp=sum(g and p for g,p in zip(gold,predicted)); fp=sum(not g and p for g,p in zip(gold,predicted)); fn=sum(g and not p for g,p in zip(gold,predicted))
    return 1.0 if tp == fp == fn == 0 else (2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0)
def evaluate(path, pipeline: TicketPipeline, candidate_name: str, collect_failures: bool = False):
    rows=json.loads(Path(path).read_text(encoding="utf-8")); predictions=[pipeline.process(r["input"]) for r in rows]
    solv=sum(p.solvable_by_ai.value == r["gold"]["solvable_by_ai"] for p,r in zip(predictions,rows))/len(rows)
    clarity=f1([not r["gold"]["is_clear"] for r in rows],[not p.clarity.is_clear for p in predictions])
    routing=f1([r["gold"]["requires_technical_team"] for r in rows],[p.requires_technical_team for p in predictions])
    pairs=[(p,r) for p,r in zip(predictions,rows) if r["gold"]["relevant_source_ids"]]
    citations=sum(bool({c.id for c in p.citations}&set(r["gold"]["relevant_source_ids"])) for p,r in pairs)/len(pairs) if pairs else 0.0
    metrics={"solvability_accuracy":round(solv,4),"clarity_f1":round(clarity,4),"technical_routing_f1":round(routing,4),"citation_hit_rate":round(citations,4),"avg_cost_usd_per_ticket":round(sum(p.telemetry.cost_usd for p in predictions)/len(predictions),4)}
    latency=sorted(p.telemetry.latency_ms for p in predictions); extras={"module_accuracy":round(sum(p.classification.module == r["gold"]["module"] for p,r in zip(predictions,rows))/len(rows),4),"p95_latency_ms":round(latency[max(0,int(len(latency)*.95)-1)],2)}
    if collect_failures:
        extras["failures"] = [{"ticket_id": r["input"]["ticket_id"], "module_expected":r["gold"]["module"], "module_predicted":p.classification.module,
          "solvability_expected":r["gold"]["solvable_by_ai"], "solvability_predicted":p.solvable_by_ai.value,
          "technical_expected":r["gold"]["requires_technical_team"], "technical_predicted":p.requires_technical_team}
          for p,r in zip(predictions,rows) if p.classification.module != r["gold"]["module"] or p.solvable_by_ai.value != r["gold"]["solvable_by_ai"] or p.requires_technical_team != r["gold"]["requires_technical_team"]]
    return {"schema_version":"1.0","candidate_name":candidate_name,"dataset":Path(path).name,"n_tickets":len(rows),"metrics":metrics},extras
