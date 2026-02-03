import re
import pandas as pd
from typing import List, Tuple

LANG_MAP = {
    "英语": "English", "英文": "English", "en": "English",
    "日语": "Japanese", "日文": "Japanese", "ja": "Japanese",
    "法语": "French", "法文": "French", "fr": "French",
    "德语": "German", "德文": "German", "de": "German",
}


def extract_languages(text: str) -> List[str]:
    langs = []
    for k, v in LANG_MAP.items():
        if k in text.lower() and v not in langs:
            langs.append(v)
    return langs


def chinese_ratio(s: str) -> float:
    if not s:
        return 0.0
    s = str(s)
    return sum(1 for c in s if "\u4e00" <= c <= "\u9fff") / max(len(s), 1)


def detect_chinese_columns(df: pd.DataFrame, sample_n: int = 50) -> List[Tuple[str, float]]:
    scores = []
    for col in df.columns:
        sample = df[col].dropna().astype(str).head(sample_n)
        if sample.empty:
            scores.append((col, 0.0))
            continue
        ratios = [chinese_ratio(x) for x in sample]
        scores.append((col, sum(ratios) / len(ratios)))

    return sorted(scores, key=lambda x: x[1], reverse=True)
