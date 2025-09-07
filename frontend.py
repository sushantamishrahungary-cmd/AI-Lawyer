import streamlit as st
from rag_pipeline import answer_query, retrieved_docs, llm_model

uploaded_file = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=False)
user_query = st.text_area("Enter your query:", height=150, placeholder="Ask anything...")
ask_query = st.button("Ask AI Lawyer (Sushanta Mishra)")

if ask_query:
    if uploaded_file:
        st.chat_message("user").write(user_query)
        retrieved_docs=retrieved_docs(user_query)
        response=answer_query(documents=retrieved_docs, model=llm_model, user_query=user_query)
        st.chat_message("AI Lawyer").write(response)
    else:
        st.error("Please upload your PDF")