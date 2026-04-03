#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#使用镜像站：https://hf-mirror.com
"""
公司规章制度问答助手
基于 Streamlit + Ollama + RAG
streamlit run CompanyRulesChat.py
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
    page_title="公司规章制度问答助手",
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
st.title("公司规章制度问答助手")

# 确保 data 目录存在
os.makedirs("data", exist_ok=True)

# 检查文件是否存在
data_file = "data/公司规章制度.txt"
if not os.path.exists(data_file):
    test_content = """公司规章制度

第一章 工作时间
标准工作时间：周一至周五，上午 9:00-12:00，下午 13:00-18:00，午休时间 12:00-13:00。

第二章 考勤管理
迟到 30 分钟以内扣款 50 元；迟到 30 分钟以上按旷工半天处理；月累计迟到 3 次给予警告处分。

第三章 请假制度
事假需提前 3 天申请；病假需提供医院证明；年假：1-10 年 5 天，10-20 年 10 天，20 年以上 15 天。

第四章 加班规定
工作日加班 1.5 倍工资，周末 2 倍，法定节假日 3 倍。

第五章 薪酬福利
每月 10 日发放工资；五险一金齐全；年度体检；带薪年假；节日福利；生日礼金。

第六章 职业发展
晋升通道：初级 - 中级 - 高级 - 专家；每年 2 次晋升评审；提供培训补贴。

第七章 离职管理
辞职需提前 30 天申请；离职交接期为 7 天；离职证明在交接完成后开具。"""

    with open(data_file, "w", encoding="utf-8") as f:
        f.write(test_content)
    st.info(" 已创建公司规章制度文档，位于 data/公司规章制度.txt")

# 读取文档内容
with open(data_file, "r", encoding="utf-8") as f:
    content = f.read()

# 初始化聊天历史
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "你好，我是公司规章制度问答助手。您可以问我关于考勤、请假、加班、薪酬福利等问题。"}
    ]

# 显示聊天历史
for message in st.session_state.messages:
    avatar = "🤖" if message["role"] == "assistant" else "👤"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# 处理用户输入
if prompt := st.chat_input("请输入您想了解的问题..."):
    # 添加用户消息到历史
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 显示用户消息
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # 生成 AI 回复
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("正在查询公司规章制度..."):
            try:
                # 构建提示词
                system_prompt = """你是一位专业的公司规章制度问答助手。请根据提供的公司规章制度文档，准确、简洁地回答员工的问题。
如果文档中没有相关信息，请如实告知。"""

                prompt_text = f"""请根据以下公司规章制度资料回答问题。

【公司规章制度资料】
{content}

【员工问题】
{prompt}

【回答】"""

                # 调用 Ollama 生成回复
                response = llm.chat([
                    ChatMessage(role="system", content=system_prompt),
                    ChatMessage(role="user", content=prompt_text)
                ])
                ai_response = response.message.content

                st.markdown(ai_response)

                # 添加 AI 回复到历史
                st.session_state.messages.append({"role": "assistant", "content": ai_response})

            except Exception as e:
                error_msg = f"抱歉，查询时出现错误：{str(e)}"
                st.markdown(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})
