import streamlit as st
import requests

API_URL = "http://52.188.224.88:8000/query"

st.title("Financial ESG Intelligence Assistant")

query = st.chat_input("Ask your financial ESG question")

if query:

    with st.chat_message("user"):
        st.write(query)

    response = requests.post(
        API_URL,
        json={"query": query}
    )

    result = response.json()

    with st.chat_message("assistant"):
        st.write(result["response"])
