import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from langchain_core.tools import tool
from typing import List

def make_tools(session):
    @tool("build_dtm_tool")
    def build_dtm_tool(ngram_range: List[int] = [1, 1]):
        """
        Builds the document-term matrix from session.dataframe["text"].
        
        Args:
            ngram_range: The lower and upper boundary of the range of n-values for different n-grams to be extracted.
        """
        vectorizer = CountVectorizer(ngram_range=tuple(ngram_range))
        feature_matrix = vectorizer.fit_transform(session.dataframe["text"])
        feature_names = vectorizer.get_feature_names_out()
        
        session.feature_matrix = feature_matrix
        session.feature_names = feature_names
        session.artifacts["count_vectorizer"] = vectorizer
        
        # Sparsity calculation
        non_zero = feature_matrix.nnz
        n_rows, n_cols = feature_matrix.shape
        total_elements = n_rows * n_cols
        sparsity_pct = 100 * (1 - non_zero / total_elements)
        
        summary = {
            "result_id": session.next_result_id("dtm"),
            "non_zero": int(non_zero),
            "total_elements": int(total_elements),
            "sparsity_pct": float(sparsity_pct)
        }
        
        session.store_result("build_dtm_tool", {"ngram_range": ngram_range}, summary)
        return summary

    @tool("term_frequency_tool")
    def term_frequency_tool(top_n: int = 10):
        """
        Aggregates term frequencies across all documents in the global DTM.
        
        Args:
            top_n: Number of top terms to include in the summary.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"error": "DTM not built yet"}
            
        # Sum columns
        freqs = np.array(session.feature_matrix.sum(axis=0)).flatten()
        df_freq = pd.DataFrame({
            "term": session.feature_names,
            "frequency": freqs
        }).sort_values(by="frequency", ascending=False)
        
        top_terms = [(row.term, int(row.frequency)) for _, row in df_freq.head(top_n).iterrows()]
        
        summary = {
            "result_id": session.next_result_id("tf"),
            "message": "Term frequencies computed",
            "top_terms": top_terms
        }
        
        session.store_result("term_frequency_tool", {"top_n": top_n}, summary, full_report=df_freq)
        return summary

    @tool("dtm_heatmap_tool")
    def dtm_heatmap_tool(n_terms: int = 20, n_documents: int = 20):
        """
        Heatmap of a slice of the raw document-term matrix.
        
        Args:
            n_terms: Number of terms (columns) to include.
            n_documents: Number of documents (rows) to include.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"error": "DTM not built yet"}
            
        # Slice
        slice_matrix = session.feature_matrix[:n_documents, :n_terms].toarray()
        slice_terms = session.feature_names[:n_terms]
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(slice_matrix, annot=True, fmt="d", xticklabels=slice_terms, ax=ax)
        session.pending_figure = fig
        
        summary = {
            "result_id": session.next_result_id("heatmap"),
            "slice_shape": slice_matrix.shape,
            "slice_values": slice_matrix.tolist()
        }
        
        session.store_result("dtm_heatmap_tool", {"n_terms": n_terms, "n_documents": n_documents}, summary)
        return summary

    return [build_dtm_tool, term_frequency_tool, dtm_heatmap_tool]
