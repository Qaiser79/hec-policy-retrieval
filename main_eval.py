from src.loader import PDFloader
from src.chunker import TextChunker
from src.retrievers.bm25 import BM25Retriever
from src.evaluater import Evaluater
from src.retrievers.vector import VectorRetriever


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
vector= VectorRetriever(all_chunks)
evaluater=Evaluater("data/evaluation_question_set2.csv",bm25,vector)
#query= "What support should universities provide to students with disabilities?"
bm25_results= evaluater.run_bm25()#bm25.search(query)
bm25_accuracy = bm25_results["correct"].mean()

print("\nBM25 Accuracy:", round(bm25_accuracy,2))
#results=vector_db.search(query)
#vector Evaluation

vector_results=evaluater.run_vector()
vector_accuracy= vector_results["correct"].mean()

print("\nVector Accuracy:", round(vector_accuracy,2))

bm25_results.to_csv(
    "data/bm25_results_set2.csv",
    index=False
)

vector_results.to_csv(
    "data/vector_results_set2.csv",
    index=False
)

print("\nResults saved successfully")
