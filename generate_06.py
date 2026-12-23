"""Phase 6 - Generation

Posts a request to Ollama with the model and builds a prompt containing
the context and question. Generates a response to the question using the context.

Running this file starts an interactive session: type a question to get an answer
from your document, or "quit" to exit.

"""
import requests

from store_04 import load_store
from retrieve_05 import retrieve

def build_prompt(question, chunks):
    """ Combines the chunks to make the context and provides
    instructions as well as the question.

    Args:
        question (str): Question that the LLM is answering
        chunks (list[str]): The chunks that we need to combine to form the context

    Returns:
        str: The prompt instructions we are providing to the LLM.

    """
    context = "\n\n".join(chunks)
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {question}"""
    return prompt

def generate(prompt):
    """ Generate a response from model with prompt

    Args: 
        prompt (str): the prompt containing the context and question
    
    Returns:
        str: The LLM's response to the question using the context
    
    """
    response = requests.post("http://localhost:11434/api/generate", json = {
        "model": "llama3.2",
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0}
    })
    if response.status_code == 200:
        return response.json()["response"]
    else:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")

def answer(question, vectors, chunks):
    """ Provides an answer to the question by building the prompt
    and generating the response. 
    
    Args: 
        question (str): The question the user asks.
        vectors (np.ndarray): The stored embeddings, shape (N, 384).
        chunks (list[str]): The matching chunk text


    Returns:
        str: The LLM's answer based on the retrieved context.
    """
    results = retrieve(question, vectors, chunks)
    prompt = build_prompt(question, results)
    return generate(prompt)

if __name__ == "__main__":
    vectors, chunks = load_store()
    while True:
        question = input("Ask a question: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue
        print(answer(question, vectors, chunks))
