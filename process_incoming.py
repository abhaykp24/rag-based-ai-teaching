import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests

def create_embeddings(text_file):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model" : "bge-m3",
        "input" : text_file
    })

    embedding = r.json()['embeddings']
    return embedding

df = joblib.load("embeddings.joblib")

incoming_query = input("Ask a question: ")
question_embedding = create_embeddings(incoming_query)[0]

# Find similarities of question_embedding with other embeddings
# print(np.vstack(df['embedding'].values)). (vstack-vertically stack. This gives us the 2-d vector.
# print(np.vstack(df['embedding']).shape)
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarities)
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
print(max_indx)
new_df = df.loc[max_indx]
print(new_df[["title", "number", "text"]])
