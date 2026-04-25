import streamlit as st

st.set_page_config(page_title="RAG Test", page_icon="🏥")
st.title("RAG Hallucination Detection")
st.write("App is running!")

# Initialize session state
if "count" not in st.session_state:
    st.session_state.count = 0

if st.button("Click me"):
    st.session_state.count += 1
    st.write(f"Count: {st.session_state.count}")

st.info("If you see this, the app is working!")
