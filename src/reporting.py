from pathlib import Path

def build_html_report(df, narrative_summary, cluster_summary, top_matches, results_dir, reports_dir, ml_metrics):
    p = Path(reports_dir)
    p.mkdir(parents=True, exist_ok=True)
    def table(x, n=80):
        return "<p>Дані відсутні.</p>" if x.empty else x.head(n).to_html(index=False, escape=True, classes="data-table")
    selected = [c for c in ["doc_id","chunk_id","title","predicted_class","confidence","risk_score","ml_cluster_id","narrative_name","narrative_category","narrative_score","matched_keywords","matched_phrases"] if c in df.columns]
    html = f"""<!DOCTYPE html><html lang='uk'><head><meta charset='UTF-8'><title>Звіт</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;line-height:1.45}}.card{{border:1px solid #ddd;border-radius:8px;padding:16px;margin-bottom:24px;background:#fafafa}}.data-table{{border-collapse:collapse;width:100%;font-size:13px}}.data-table th{{background:#eee;border:1px solid #ccc;padding:7px;text-align:left}}.data-table td{{border:1px solid #ddd;padding:7px;vertical-align:top}}img{{max-width:880px;display:block;margin:12px 0 24px;border:1px solid #ddd}}</style></head><body>
<h1>Звіт системи виявлення дезінформації та формування наративів</h1>
<div class='card'><h2>Загальна інформація</h2><p>Фрагментів: <b>{len(df)}</b></p><p>Наративів: <b>{df['narrative_name'].nunique()}</b></p><p>ML-кластерів: <b>{df['ml_cluster_id'].nunique()}</b></p><p>Метрики ML-класифікатора: <b>{ml_metrics}</b></p></div>
<div class='card'><h2>Графіки</h2><img src='../results/class_distribution.png'><img src='../results/narrative_distribution.png'><img src='../results/category_distribution.png'><img src='../results/ml_cluster_distribution.png'><img src='../results/confidence_distribution.png'><img src='../results/top_keywords.png'></div>
<div class='card'><h2>Узагальнення за наративами</h2>{table(narrative_summary)}</div>
<div class='card'><h2>ML-кластери</h2>{table(cluster_summary)}</div>
<div class='card'><h2>Результати аналізу</h2>{table(df[selected])}</div>
<div class='card'><h2>Топ-3 збіги з базою наративів</h2>{table(top_matches)}</div>
</body></html>"""
    (p/"report.html").write_text(html, encoding="utf-8")
