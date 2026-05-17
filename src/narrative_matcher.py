from dataclasses import dataclass
import pandas as pd
from src.text_utils import clean_for_display, tokenize_uk, root_match

@dataclass
class NarrativeMatch:
    narrative_id: str
    narrative_name: str
    category: str
    description: str
    risk_level: str
    score: float
    matched_keywords: list
    matched_phrases: list

class NarrativeMatcher:
    def __init__(self, narratives, min_score=0.12):
        self.narratives = narratives
        self.min_score = min_score

    def match_text(self, text, top_n=3):
        raw = clean_for_display(text).lower()
        tokens = tokenize_uk(raw)
        matches = [self._score(n, raw, tokens) for n in self.narratives]
        matches = [m for m in matches if m.score >= self.min_score]
        return sorted(matches, key=lambda x: x.score, reverse=True)[:top_n]

    def _score(self, n, raw, tokens):
        mk = []
        for root in n.get("keywords", []):
            if any(root_match(t, str(root).lower()) for t in tokens):
                mk.append(str(root).lower())
        mp = [p.lower() for p in n.get("phrases", []) if p.lower() in raw]
        keyword_score = min(len(set(mk)) / 7.0, 0.48)
        phrase_score = min(len(set(mp)) * 0.18, 0.42)
        synergy = 0.08 if mk and mp else 0.0
        score = min(keyword_score + phrase_score + synergy, 1.0)
        return NarrativeMatch(n.get("id",""), n.get("name","Невизначений наратив"), n.get("category",""),
                              n.get("description",""), n.get("risk_level","medium"), round(score,3),
                              sorted(set(mk)), sorted(set(mp)))

    def predict_dataframe(self, df, text_column="cleaned_text"):
        result = df.copy()
        rows = []
        main = {k: [] for k in ["narrative_id","narrative_name","narrative_category","narrative_description",
                                "narrative_risk_level","narrative_score","matched_keywords","matched_phrases"]}
        for idx, text in enumerate(result[text_column].astype(str)):
            matches = self.match_text(text)
            if matches:
                best = matches[0]
                vals = [best.narrative_id, best.narrative_name, best.category, best.description, best.risk_level,
                        best.score, ", ".join(best.matched_keywords), ", ".join(best.matched_phrases)]
                for k, v in zip(main.keys(), vals):
                    main[k].append(v)
                for rank, m in enumerate(matches, 1):
                    rows.append({"row_index": idx, "rank": rank, "narrative_id": m.narrative_id,
                                 "narrative_name": m.narrative_name, "category": m.category, "score": m.score,
                                 "matched_keywords": ", ".join(m.matched_keywords), "matched_phrases": ", ".join(m.matched_phrases),
                                 "risk_level": m.risk_level})
            else:
                vals = ["unknown", "Невизначений наратив", "Невизначено", "Збіг з базою наративів не знайдено.",
                        "low", 0.0, "", ""]
                for k, v in zip(main.keys(), vals):
                    main[k].append(v)
        for k, v in main.items():
            result[k] = v
        return result, pd.DataFrame(rows)
