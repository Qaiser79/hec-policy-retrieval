from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class VectorRetriever:
    def __init__(self, chunks):
        self.chunks=chunks

        self.model= SentenceTransformer('all-MiniLM-L6-v2')
        self.texts= [chunk["chunk"] for chunk in chunks]

        #embeddings
        self.embeddings= self.model.encode(
            self.texts, 
            convert_to_numpy=True
        )

        #FIASS index
        dimension= self.embeddings.shape[1]
        self.index=faiss.IndexFlatL2(dimension)

        self.index.add(self.embeddings)
    
    def search(self, query, top_k=3):
        query_embeddings= self.model.encode(
            [query],
            convert_to_numpy=True
        )
        #search Index
        distance, indices = self.index.search(
            query_embeddings,
            top_k
        )

        results= []

        for i, idx in enumerate(indices[0]):
            results.append({
                "score": float(distance[0][i]),
                "source": self.chunks[idx]["source"],
                "chunk": self.chunks[idx]["chunk"]
            })

            return results
