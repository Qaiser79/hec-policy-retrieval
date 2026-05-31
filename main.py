from src.loader import PDFloader
from src.chunker import TextChunker
from src.retrievers.bm25 import BM25Retriever
#from src.retrievers.vector import VectorRetriever

loader = PDFloader("documents")
docs= loader.load_pdfs()

chunker=TextChunker()#TextChunker(chunk_size=300,overlap=50)


all_chunks=[]

for doc in docs:
    chunks=chunker.chunk_text(doc["text"])
    for chunk in chunks:
        all_chunks.append({
            "source": doc["file_name"],
            "chunk": chunk
        })
print("Total chunks:", len(all_chunks))
bm25= BM25Retriever(all_chunks)
#vector_db= VectorRetriever(all_chunks)
query= "What support should universities provide to students with disabilities?"
results= bm25.search(query)
#results=vector_db.search(query)

for i, result in enumerate(results):
    print(f"\nResult {i+1}")
    print("Source:", result["source"])
    print("Score", result["score"])
    #print("Distance:", result["score"])
    print("Chunk:\n")
    print(result["chunk"][:1000])

#first_text=docs[0]["text"]
#chunks=chunker.chunk_text(first_text)

#print("Total chunks", len(chunks))
#print("\nSample chunk:\n")
#print(chunks[0])
