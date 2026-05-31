import pandas as pd
from src.retrievers.bm25 import BM25Retriever

class Evaluater:

    def __init__(self, csv_path,bm25_retriever, vector_retriever):
        self.df= pd.read_csv(csv_path)
        self.df.columns = (
            self.df.columns
            .str.strip()
            .str.lower()
        )
        #print(self.df.columns.tolist())
        self.df=self.df[["question","expected_document"]]

        self.bm25=bm25_retriever
        self.vector= vector_retriever

    def run_bm25(self):
        results = []

        for _, row in self.df.iterrows():
            query=row["question"]
            expected= row["expected_document"]
            bm25_results= self.bm25.search(query, top_k=1)
            predicted= bm25_results[0]["source"]

            results.append({
                "question": query,
                "expected": expected,
                "predicted": predicted,
                "correct": predicted==expected
            })

        return pd.DataFrame(results)
    
    #Vector

    def run_vector(self):
        results= []
        for _, row in self.df.iterrows():
            query=row["question"]
            expected=row["expected_document"]
            result = self.vector.search(query,top_k=1)

            predicted= result[0]["source"]
            results.append({
                "question": query,
                "expected_document": expected,
                "predicted_document": predicted,
                "correct": predicted==expected
            })

        return pd.DataFrame(results)