from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


@dataclass
class Document:
    id: str
    source_type: str
    text: str
    subject: str
    module: str | None
    role: str | None = None
    solution: str | None = None
    steps: list[str] | None = None
    root_cause: str | None = None
    error_codes: list[str] | None = None
    config_keys: list[str] | None = None


class KnowledgeBase:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.by_id = {d.id: d for d in documents}

    @classmethod
    def build(cls, tickets_path: str | Path, modules_dir: str | Path = "data/modules") -> "KnowledgeBase":
        tickets = json.loads(Path(tickets_path).read_text(encoding="utf-8"))
        docs: list[Document] = []
        for t in tickets:
            docs.append(Document(
                id=t["ticket_id"], source_type="ticket", subject=t["subject"], module=t.get("module"),
                role=t.get("resolved_by_role"), solution=t.get("solution", ""), steps=t.get("resolution_steps", []),
                root_cause=t.get("root_cause", ""), error_codes=t.get("error_codes", []),
                config_keys=t.get("config_keys", []),
                text=" ".join(str(x or "") for x in [t.get("subject"), t.get("description"), t.get("attachments_text"), t.get("root_cause"), t.get("solution"), " ".join(t.get("error_codes", [])), " ".join(t.get("config_keys", []))]),
            ))
        for path in sorted(Path(modules_dir).glob("*.txt")):
            module = path.stem
            text = path.read_text(encoding="utf-8")
            docs.append(Document(id=f"MOD-{module.upper().replace('_', '_')}", source_type="module_note", text=text, subject=f"{module} module notes", module=module))
        return cls(docs)

    def save(self, directory: str | Path) -> None:
        path = Path(directory); path.mkdir(parents=True, exist_ok=True)
        (path / "documents.json").write_text(json.dumps([asdict(x) for x in self.documents], ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "KnowledgeBase":
        raw = json.loads((Path(directory) / "documents.json").read_text(encoding="utf-8"))
        return cls([Document(**d) for d in raw])
