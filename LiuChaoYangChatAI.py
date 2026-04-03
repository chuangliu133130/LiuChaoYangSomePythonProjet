#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#使用镜像站：https://hf-mirror.com
"""
刘朝阳的聊天助手小羊小羊
基于 Streamlit + Ollama 的聊天应用
streamlit run LiuChaoYangChatAI.py
"""

import streamlit as st
from llama_index.llms.ollama import Ollama
from llama_index.core.llms import ChatMessage
import os

# 配置 Ollama
llm = Ollama(
    model="kimi-k2.5:cloud",
    base_url="http://localhost:11434",
    temperature=0.7,
    request_timeout=120.0
)

# 设置页面配置
st.set_page_config(
    page_title="刘朝阳的聊天助手小羊小羊",
    page_icon="",
    layout="wide"
)

# 自定义 CSS 样式
st.markdown("""
<style>
.stChatMessage {
    border-radius: 10px;
    padding: 10px;
    margin: 10px 0;
}
.stChatMessage[data-testid="stChatMessage"]:nth-child(odd) {
    background-color: #f0f2f6;
}
.stChatInput {
    border-radius: 20px;
}
h1 {
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# 标题
st.title("刘朝阳的聊天助手小羊小羊")

# 初始化聊天历史
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "你好，我是小羊 AI 助手，有什么可以帮助你的么？"}
    ]

# 显示聊天历史
for message in st.session_state.messages:
    avatar = "🤖" if message["role"] == "assistant" else "👤"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# 处理用户输入
if prompt := st.chat_input("请输入你的问题或想说的话..."):
    # 添加用户消息到历史
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 显示用户消息
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # 生成 AI 回复
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("思考中..."):
            try:
                # 构建对话历史
                chat_history = [
                    ChatMessage(
                        role="system",
                        content="你是一位专业、友好的 AI 助手，名字叫小羊。请用中文与用户进行自然、流畅的对话。"
                    )
                ]

                # 添加历史对话
                for msg in st.session_state.messages:
                    role = "assistant" if msg["role"] == "assistant" else "user"
                    chat_history.append(ChatMessage(role=role, content=msg["content"]))

                # 调用 Ollama 生成回复
                response = llm.chat(chat_history)
                ai_response = response.message.content

                st.markdown(ai_response)

                # 添加 AI 回复到历史
                st.session_state.messages.append({"role": "assistant", "content": ai_response})

            except Exception as e:
                error_msg = f"抱歉，出现了一些问题：{str(e)}"
                st.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
