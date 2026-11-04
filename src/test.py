import streamlit as st

st.set_page_config(page_title="AgriWise")

st.title("AgriWise")
st.write("Application is running.")

if st.button("Test button"):
    st.success("Everything is working!")