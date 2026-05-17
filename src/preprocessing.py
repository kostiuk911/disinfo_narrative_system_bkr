from src.text_utils import clean_for_display, clean_for_analysis

def preprocess_dataframe(df, text_column="chunk_text"):
    result = df.copy()
    result["cleaned_text"] = result[text_column].apply(clean_for_display)
    result["analysis_text"] = result[text_column].apply(clean_for_analysis)
    result = result[result["cleaned_text"].str.len() > 0].copy()
    return result.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)
