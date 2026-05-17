import json
from pathlib import Path

class NarrativeDatabase:
    def __init__(self, path):
        self.path = Path(path)
        self.narratives = json.loads(self.path.read_text(encoding="utf-8"))
    def all(self):
        return self.narratives
