import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from langchain_core.tools import tool
from sklearn.metrics.pairwise import cosine_similarity

def make_tools(session):
    @tool
    def cosine_similarity_tool(doc_index_a: int, doc_index_b: int) -> dict:
        """
        Computes the cosine similarity between two documents in the working dataset.
        
        Args:
            doc_index_a (int): Index of the first document.
            doc_index_b (int): Index of the second document.
        """
        if session.feature_matrix is None:
            return {"error": "DTM not built. Please run build_dtm_tool first."}
        
        # Extract the rows for the two documents
        vec_a = session.feature_matrix[doc_index_a]
        vec_b = session.feature_matrix[doc_index_b]
        
        # Compute cosine similarity
        similarity = cosine_similarity(vec_a, vec_b)[0][0]
        
        summary = {
            "result_id": session.next_result_id("cosine_sim"),
            "doc_index_a": doc_index_a,
            "doc_index_b": doc_index_b,
            "similarity": float(similarity)
        }
        
        session.store_result("cosine_similarity_tool", {"doc_index_a": doc_index_a, "doc_index_b": doc_index_b}, summary)
        return summary

    @tool
    def feature_correlation_matrix_tool(top_n: int = 20) -> dict:
        """
        Computes the Pearson correlation matrix for the top-N terms by variance.
        Builds a heatmap and stores it in session.pending_figure.
        
        Args:
            top_n (int): Number of top-variance terms to include.
        """
        if session.feature_matrix is None:
            return {"error": "DTM not built. Please run build_dtm_tool first."}
        
        # Convert to dense for correlation calculation
        dense_matrix = session.feature_matrix.toarray()
        df_dtm = pd.DataFrame(dense_matrix, columns=session.feature_names)
        
        # Calculate variance and select top N
        variances = df_dtm.var()
        top_terms = variances.nlargest(top_n).index.tolist()
        
        # Compute correlation matrix
        corr_matrix = df_dtm[top_terms].corr(method='pearson')
        
        # Build heatmap
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".4f", ax=ax)
        plt.title(f"Top {len(top_terms)} Terms Correlation Matrix")
        session.pending_figure = fig
        
        summary = {
            "result_id": session.next_result_id("corr_matrix"),
            "selected_terms": top_terms,
            "correlation_matrix": corr_matrix.values.tolist()
        }
        
        session.store_result("feature_correlation_matrix_tool", {"top_n": top_n}, summary)
        return summary

    return [cosine_similarity_tool, feature_correlation_matrix_tool]
