from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

model=GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')

docs=[
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]
#docs expects list of string

query='Who is MS Dhoni'  # expects string

doc_embed=model.embed_documents(docs)
query_embed=model.embed_query(query)

score=cosine_similarity([query_embed],doc_embed)
# cosine_similarity expects both the input as array

index=np.argmax(score[0])

print(query)
print('Similarity score is',score[0][index])
print(docs[index])