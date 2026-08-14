# Converting the cunks to embeddings. Bascially we are doing the vectorization. Why we are doing the vectorixation?? because we are comparing 2 text. we are comparing the user input with the chunks we have.

import requests
import json
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embeddings(text_file):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model" : "bge-m3",
        "input" : text_file
    })

    embedding = r.json()['embeddings']
    return embedding

jsons = os.listdir("jsons") # List all the json
mydict = []
chunk_id = 0

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating Embeddings for {json_file}")
    embeddings = create_embeddings([c['text'] for c in content['chunks']])

    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id+=1
        mydict.append(chunk)
# print(mydict)

df = pd.DataFrame.from_records(mydict)
# Save this dataframe.
joblib.dump(df, "embeddings.joblib")
