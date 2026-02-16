from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

model=GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')

docs=[
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]

result=model.embed_documents(docs)

print(result)