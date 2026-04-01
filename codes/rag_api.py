from fastapi import FastAPI

from llama_index.core import StorageContext, load_index_from_storage

storage_context = StorageContext.from_defaults(persist_dir="../models/vectore_index_lm_text_chatGPT")
vector_index = load_index_from_storage(storage_context)
query_engine = vector_index.as_query_engine()

app = FastAPI()

@app.get("/")
async def root():
	return {"message": "Hello World!"}

@app.get("/chat_gpt")
async def rag_chatgpt_get(user_message):
	return {"message": query_engine.query(user_message).response}
