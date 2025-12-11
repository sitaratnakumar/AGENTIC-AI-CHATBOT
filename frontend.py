import streamlit as st

st.set_page_config(page_title="Langgraph AI Agent",layout="centered")
st.title("Chatbot AI Agent")
st.write("Create and Interact with AI Agent")

system_prompt=st.text_area("Define you're AI Agent: ", height=70,placeholder="type you're system prompt here.....")

MODEL_NAMES_GROQ=["llama-3.3-70b-versatile"]
MODEL_NAMES_OPENAI=["gpt-4o-mini"]

provider=st.radio("Select Provider:",{"Groq","OpenAI"})

if provider =="Groq":
    select_model=st.selectbox("select Groq model:",MODEL_NAMES_GROQ)
elif provider =="OpenAI":
    select_model=st.selectbox("select OpenAI model:",MODEL_NAMES_OPENAI)

allow_web_search=st.checkbox("Allow Web Search")

user_query=st.text_area("Enter Your Query: ",height=150,placeholder="Ask Anything!..")
API_URL="http://127.0.0.1:9999/chat"
if st.button("Ask Agent!"):
    
    if user_query.strip():
        import requests
        payload={ "model_name":select_model,"model_provider":provider,
                 "system_prompt":system_prompt,"message":user_query,
                 "allow_serach":allow_web_search}
        response=requests.post(API_URL,json=payload)
        if response.status_code==200:
            response_data =response.json()
            if "error" in response_data:
                st.error(response_data["error"])
            else:
                st.subheader("Agent Repsonse")
                st.markdown(f"**Final Response:** {response_data}")
