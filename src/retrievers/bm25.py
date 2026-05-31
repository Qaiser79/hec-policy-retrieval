from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self,chunks):

        self.raw_chunks=chunks
        self.tokenized_chunks = [
            chunk["chunk"].split()
            for chunk in chunks
        ]
        self.bm25= BM25Okapi(self.tokenized_chunks)

    def search(self,query,top_k=3):
        tokenized_query=query.split()
        scores=self.bm25.get_scores(tokenized_query)

        ranked_indices= sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results= []

        for idx in ranked_indices[:top_k]:
            results.append({
                "score": scores[idx],
                "source": self.raw_chunks[idx]["source"],
                "chunk": self.raw_chunks[idx]["chunk"]
            })

        return results
