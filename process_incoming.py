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

def inference(prompt):
     r = requests.post("http://localhost:11434/api/generate", json={
            "model" : "llama3.2",
            "prompt" : prompt,
            "stream" : False
        })
     response = r.json()
     print(response)
     return response 


df = joblib.load("embeddings.joblib")

incoming_query = input("Ask a question: ")
question_embedding = create_embeddings(incoming_query)[0]

# Find similarities of question_embedding with other embeddings
# print(np.vstack(df['embedding'].values)). (vstack-vertically stack. This gives us the 2-d vector.
# print(np.vstack(df['embedding']).shape)
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarities)
top_results = 3
max_indx = similarities.argsort()[::-1][0:top_results]
# print(max_indx)
new_df = df.loc[max_indx]
# print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching web development using sigma web development course.Here are the video subtitle chunks contating video title, video number, start time in seconds, end time in seconds and the text at that time:

{new_df[['title', 'number', 'start', 'end', 'text']].to_json(orient="records")}
-------------------------------
"{incoming_query}"
User asked this question realted to the video chunks, you have to answer in a human way ( do not mention the above format, it's just for you)where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can answer only the qustions related tot the course.
'''
with open("prompt.txt","w") as f:
    f.write(prompt)

response = inference(prompt)["response"]
print(response)

with open("response.txt","w") as f:
    f.write(response)

# for index, item in new_df.iterrows():
#     print(index, item['number'], item['title'], item["text"], item['start'], item['end'])
