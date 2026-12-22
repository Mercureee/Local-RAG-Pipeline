"""Phase 5 - Retrieval 

Embeds a question with the same model used for the chunks, 
scores it against every stored chunk vector, and returns the most relevant chunks

"""
import numpy as np

from store_04 import load_store
from embed_03 import embed_chunks

def retrieve(question, vectors, chunks, k = 3):
    """Find the k chunks most relevant to a question.

    Args:
        question (str): The question to search the document for.
        vectors (np.ndarray): The stored embeddings, shape (N, 384).
        chunks (list[str]): The matching chunk text
        k (int): How many chunks to return. Defaults to 3. 
    
    Returns:
        list[str]: The text of the top k chunks, ordered from most 
        to least similar to the question. 
    
    """
    embedded_question = embed_chunks([question])

    query_vector = embedded_question[0]
    scores = vectors @ query_vector


    sorted_positions = np.argsort(scores)
    top_positions = sorted_positions[::-1][:k]
    top_chunks = []

    for x in top_positions:
        top_chunks.append(chunks[x])
    return top_chunks    

if __name__ == "__main__":
    vectors, chunks = load_store()
    question = "What are the limitations of a Heliodon distributed cache?"
    results = retrieve(question, vectors, chunks)
    for x in results:
        print(x)
        print("--------")