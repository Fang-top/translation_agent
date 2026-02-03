import json
import re
from typing import List
from tenacity import retry, stop_after_attempt, wait_exponential

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage


def get_llm():
    return ChatOllama(
        model="qwen2.5:7b",
        temperature=0.2,
    )


def _strip_code_block(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text)
    text = re.sub(r"```$", "", text)
    return text.strip()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
def translate_batch(texts: List[str], target_lang: str) -> List[str]:
    """
    Translate a batch of texts to target language.
    Return a JSON array with the same length.
    """
    llm = get_llm()

    numbered = "\n".join([f"{i+1}. {t}" for i, t in enumerate(texts)])

    system = SystemMessage(content="You are a professional multilingual translator.")
    user = HumanMessage(
        content=(
            f"Translate the following texts into {target_lang}.\n\n"
            "Rules:\n"
            "- Keep meaning identical\n"
            "- Do NOT add explanations\n"
            "- Preserve numbers and symbols\n"
            "- Output ONLY a JSON array of strings\n"
            f"- The array length must be {len(texts)}\n\n"
            f"Texts:\n{numbered}"
        )
    )

    resp = llm.invoke([system, user])
    content = _strip_code_block(resp.content)

    data = json.loads(content)
    if not isinstance(data, list) or len(data) != len(texts):
        raise ValueError("Invalid model output")

    return [str(x) for x in data]
