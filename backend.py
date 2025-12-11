from pydantic import BaseModel
from typing import List
from fastapi import FastAPI
from ai_agent import get_reponse_from_ai_agent

ALLOWED_MODEL_NAMES=["llama-3.3-70b-versatile","gpt-4o-mini"]

class RequestState(BaseModel):
    model_name:str
    model_provider:str
    system_prompt:str
    message:str          # make this a string
    allow_search: bool   # fix typo

app=FastAPI(title="langgraph AI Agent")

@app.post("/chat")
def chat_endpoint(request:RequestState):
    if request.model_name not in ALLOWED_MODEL_NAMES:
        return {"error":"invalid model selection"}
    
    llm_id = request.model_name
    query = request.message
    allow_search = request.allow_search
    provider = request.model_provider
    system_prompt = request.system_prompt

    response = get_reponse_from_ai_agent(
        llm_id, allow_search, query, provider, system_prompt
    )
    return response


if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=9999)
