"""Phase 7 - Evaluation

Measures how well the pipeline retrieves and answers, using the test 
questions in eval_set.py:

- Retrieval hit rate at k=1 and k=3
- Answer accuracy with RAG vs. the base LLM with no retrieval
- Responses to questions the document can't answer

Requires the index to be built and Ollama running.


"""
from eval_set import ANSWERABLE, UNANSWERABLE
from store_04 import load_store
from retrieve_05 import retrieve
from generate_06 import answer, generate

def retrieval_hit_rate(vectors, chunks, k):
    """Measure how often the right chunk is retrieved.

    A question counts as a hit if any of its top k chunks contains the question's evidence phrase.
    Prints each question that misses.

    Args:
        vectors (np.ndarray): The stored embeddings, shape (N, 384).
        chunks (list[str]): The matching chunk text
        k (int): How many chunks to retrieve per question.
    
    Returns:
        float: The fraction of questions that were hits
    
    """
    hits = 0
    for item in ANSWERABLE:
        retrieved_chunks = retrieve(item["question"], vectors, chunks, k)
        joined = "\n".join(retrieved_chunks)
        if item["evidence"].lower() in joined.lower():
            hits+=1
        else:
            print(item["question"])
    return hits / len(ANSWERABLE)

def answer_accuracy(vectors, chunks):
    """Compare answer accuracy with and without retrieval

    Each question is answered twice: once by the full RAG pipeline and once by the LLM alone.
    An answer counts as correct if it contains the question's keyword.
    Prints each RAG answer that misses, so it can be checked. 

    Args:
        vectors (np.ndarray): The stored embeddings, shape (N, 384).
        chunks (list[str]): The matching chunk text
    
    Returns:
        tuple[float, float]: The RAG accuracy and the base LLM accuracy
    """
    rag_correct = 0
    base_correct = 0

    for item in ANSWERABLE:
        rag_answer = answer(item["question"], vectors, chunks)
        base_answer = generate(item["question"])
        if item["keyword"].lower() in rag_answer.lower():
            rag_correct+=1
        else:
            print(item["question"])
            print("---------------")
            print(rag_answer)
        if item["keyword"].lower() in base_answer.lower():
            base_correct+=1
            print(item["question"])
            print("---------------")
            print(base_answer)
            
    return rag_correct / len(ANSWERABLE), base_correct / len(ANSWERABLE)
if __name__ == "__main__":
    vectors, chunks = load_store()
    print("Misses at k=1:")
    hit_rate1 = retrieval_hit_rate(vectors, chunks, k = 1)
    print(f"Top-1 hit rate: {hit_rate1:.0%}")
    print("Misses at k=3")
    hit_rate3 = retrieval_hit_rate(vectors, chunks, k = 3)
    print(f"Top-3 hit rate: {hit_rate3:.0%}")

    print("RAG Misses:")
    rag_accuracy, base_accuracy = answer_accuracy(vectors, chunks)
    print(f"RAG Accuracy: {rag_accuracy:.0%}")
    print(f"Base LLM accuracy (no retrieval): {base_accuracy:.0%}")

    for question in UNANSWERABLE:
        response = answer(question, vectors, chunks)
        print("Unanswerable Question: ")
        print(question)
        print("---------------------------")
        print(response)