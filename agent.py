import io
import pandas as pd
from dataclasses import dataclass
from typing import Optional

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from utils import extract_languages, detect_chinese_columns
from translator import translate_batch


@dataclass
class AppState:
    df: Optional[pd.DataFrame] = None
    source_col: Optional[str] = None
    result_df: Optional[pd.DataFrame] = None
    csv_bytes: Optional[bytes] = None


class TranslationAgent:
    """
    A lightweight Agent for Ollama models (no tool-calling).
    """

    def __init__(self, state: AppState):
        self.state = state
        self.llm = ChatOllama(model="qwen2.5:7b", temperature=0.2)

    def run(self, user_input: str) -> str:
        if self.state.df is None:
            return "请先上传 CSV 文件。"

        # 1. 识别目标语言
        langs = extract_languages(user_input)
        if not langs:
            return "我没有识别到目标语言，例如：英语、日语、法语。"

        # 1. 识别所有中文列（设一个阈值）
        ranked = detect_chinese_columns(self.state.df)
        chinese_cols = [col for col, score in ranked if score > 0.2]

        df = self.state.df.copy()

        for col in chinese_cols:
            texts = df[col].astype(str).fillna("").tolist()

            for lang in langs:
                results = []
                for i in range(0, len(texts), 20):
                    batch = texts[i:i + 20]
                    results.extend(translate_batch(batch, lang))

                df[f"{col}__{lang[:2].lower()}"] = results

        # 4. 导出
        self.state.result_df = df
        buf = io.StringIO()
        df.to_csv(buf, index=False, encoding="utf-8-sig")
        self.state.csv_bytes = buf.getvalue().encode("utf-8-sig")

        return f"翻译完成 ✅ 目标语言：{', '.join(langs)}"
