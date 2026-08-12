# Converting the cunks to embeddings. Bascially we are doing the vectorization. Why we are doing the vectorixation?? because we are comparing 2 text. we are comparing the user input with the chunks we have.

import requests
import json

def create_embeddings(text):
    r = requests.post("http://localhost:11434/api/embeddings", json={
        "model" : "bge-m3",
        "prompt" : text
    })

    embedding = r.json()['embedding']
    return embedding

a = create_embeddings("Cat sat on the mat")
print(a)