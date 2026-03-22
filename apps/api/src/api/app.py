from fastapi import FastAPI, Request
from pydantic import BaseModel

from openai import OpenAI
from google import genai
from groq import Groq

from api.core.conifg import config

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

def run_llm(provider: str, model_name: str, messages: list, max_tokens: int = 500):

    if provider == "openai":
        client = OpenAI(config.OPENAI_API_KEY)
        return client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            reasoning_effort="minimal",
        ).choices[0].message.content

    elif provider == "google":
        client = genai.Client(config.GOOGLE_API_KEY)
        return client.models.generate_content(
            model=model_name,
            contents=[message["content"] for message in messages],
        ).text

    else:
        client = Groq(api_key=config.GROQ_API_KEY)
        return client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
        ).choices[0].message.content
    
class ChatRequest(BaseModel):
    provider: str
    model_name: str
    messages: list[dict]

class ChatResponse(BaseModel):
    response: str

app = FastAPI()

@app.post("/chat")
def chat(request: Request, chat_request: ChatRequest) -> ChatResponse:
    result = run_llm(
        provider=chat_request.provider,
        model_name=chat_request.model_name,
        messages=chat_request.messages,
    )

    return ChatResponse(response=result)
