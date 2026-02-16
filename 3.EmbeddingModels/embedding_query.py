from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

model=GoogleGenerativeAIEmbeddings(model='gemini-embedding-001',dimensions=130)

query='What is capital of India'

result=model.embed_query(query)

print(len(result))