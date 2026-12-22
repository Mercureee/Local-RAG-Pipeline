import numpy as np

from store_04 import load_store
from embed_03 import embed_chunks

def retrieve(question, k = 3):
    embedded_question = embed_chunks([question])
    vector, chunks = load_store()

    query_vector = embedded_question[0]
    scores = vector @ query_vector


    sorted_positions = np.argsort(scores)
    top_positions = sorted_positions[::-1][:k]
    top_chunks = []

    for x in top_positions:
        top_chunks.append(chunks[x])
    return top_chunks    

if __name__ == "__main__":
    question = "What are the limitations of Heliodon"
    results = retrieve(question)
    for x in results:
        print(x)
        print("--------")