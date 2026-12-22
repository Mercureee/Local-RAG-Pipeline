"""Phase 6 - Generation

Posts a request to Ollama with the model and builds a prompt containing
the context and question. Generates a response to the question using the context.

"""
import requests

from retrieve_05 import retrieve 

def build_prompt(question, chunks):
    """ Combines the chunks to make the context and provides
    instructions as well as the question.

    Args:
        question (str): Question that the LLM is answering
        chunks(list[str]): The chunks that we need to combine to form the context
    Returns:
        str: The prompt instructions we are providing to the LLM. 
    
    """
    context = "\n\n".join(chunks)
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Questions: {question}"""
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
        "stream": False
    })
    if response.status_code == 200:
        return response.json()["response"]
    else:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")

if __name__ == "__main__":
    question = "What are the limitations of a Heliodon distributed cache?"
    results = retrieve(question)
    print("With Context:")
    print(generate(build_prompt(question, results)))
    print("----------------------------------------------")
    print("Without Context:")
    print(generate(question))