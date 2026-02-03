import streamlit as st
import pandas as pd

from agent import AppState, TranslationAgent

st.set_page_config(page_title="CSV Translation Agent", layout="wide")
st.title("多语言翻译 Agent（Ollama + LangChain）")

if "state" not in st.session_state:
    st.session_state.state = AppState()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "cancel_requested" not in st.session_state:
    st.session_state.cancel_requested = False

state = st.session_state.state

st.sidebar.header("上传 CSV")
file = st.sidebar.file_uploader("选择 CSV 文件", type=["csv"])

if file:
    state.df = pd.read_csv(file)
    st.sidebar.success("CSV 已加载")

if state.df is not None:
    st.subheader("CSV 预览")
    st.dataframe(state.df, use_container_width=True)
    st.sidebar.write(f"当前数据行数：{len(state.df)}")

st.divider()
st.subheader("Chat")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

def say(role, content):
    st.session_state.messages.append({"role": role, "content": content})
    with st.chat_message(role):
        st.markdown(content)

# ✅ 关键改动：chat_input + 终止按钮放在同一行
col1, col2 = st.columns([5, 1])

with col1:
    user_input = st.chat_input("例如：把中文列翻译成英语、日语")

with col2:
    if st.button("⛔ 终止当前翻译", use_container_width=True):
        st.session_state.cancel_requested = True
        # 同步到 state，供 agent.py 读取
        state.cancel_requested = True
        st.warning("已请求终止当前任务（将在下一批次生效）")

# ✅ 触发任务
if user_input:
    # 新任务开始前先重置取消标志
    st.session_state.cancel_requested = False
    state.cancel_requested = False

    say("user", user_input)

    agent = TranslationAgent(state)
    try:
        reply = agent.run(user_input)
        say("assistant", reply)
    except Exception as e:
        say("assistant", f"Error: {e}")

if state.csv_bytes:
    st.divider()
    st.download_button(
        "⬇️ 下载翻译后的 CSV",
        data=state.csv_bytes,
        file_name="translated.csv",
        mime="text/csv",
    )

    st.subheader("翻译结果预览")
    st.dataframe(state.result_df.head(20), use_container_width=True)
