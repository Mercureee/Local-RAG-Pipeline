"""Phase 4 - Storage

Saves the chunk embeddings and their matching text to disk so the 
document only has to be embedded once.

"""
import numpy as np
import json
from load_01 import load_document
from chunk_02 import chunk_document
from embed_03 import embed_chunks

def save_store(chunks, embeddings):
    """Write the embeddings and their text chunks to disk.

    Args: 
        chunks (list[str]): The text chunks from Phase 2,
        embeddings (np.ndarry): Array of shape(len(chunks), 384) from Phase 3. 
    """
    np.save("embeddings.npy", embeddings)
    
    with open("chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    
def load_store():
    """Read the embeddings and text chunks back from disk.

    Returns:
        tuple[list[str], np.ndarray]: The chunks and their embeddings, in the same order they were saved.
    """
    loaded = np.load("embeddings.npy")
    
    with open("chunks.json", "r", encoding="utf-8") as f:
        loaded_chunks = json.load(f)

    return loaded, loaded_chunks


if __name__ == "__main__":
    # Gets the raw text
    raw_document = load_document()
    # Converts the text into chunks
    text_chunks = chunk_document(raw_document)

    embeddings = embed_chunks(text_chunks)
    # Prints the number of chunks
    print(f"Got {len(text_chunks)} chunks to embed")

    print("Shape:", embeddings.shape)

    print("First Vector:", embeddings[0][:5])


    save_store(text_chunks, embeddings)

    vectors, chunks = load_store()

    print("length of chunks:", len(chunks))

    print("Vector:", vectors.shape)


