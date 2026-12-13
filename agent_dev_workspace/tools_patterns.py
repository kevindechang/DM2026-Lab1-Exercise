from langchain_core.tools import tool
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import pandas as pd
import numpy as np
import os
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
from PAMI.frequentPattern.topk.FAE import FAE
from PAMI.frequentPattern.maximal.MaxFPGrowth import MaxFPGrowth

def make_tools(session):
    @tool("mine_patterns_tool")
    def mine_patterns_tool(
        category_name: str,
        filtering_method: str,
        algorithm: str = "fpgrowth",
        min_sup: int = 1,
        k: int = 10
    ):
        """
        Mines frequent patterns for a specific category using a local DTM and PAMI algorithms.
        
        Args:
            category_name: The category to mine.
            filtering_method: "variance", "tfidf", or "term_frequency".
            algorithm: "fpgrowth", "topk", or "maxfpgrowth".
            min_sup: Minimum support for fpgrowth/maxfpgrowth.
            k: Number of patterns for topk.
        """
        df_cat = session.dataframe[session.dataframe["category_name"] == category_name].copy()
        if df_cat.empty:
            return {"patterns": [], "note": "category not found"}
            
        vectorizer = CountVectorizer(stop_words="english")
        dtm = vectorizer.fit_transform(df_cat["text"])
        terms = vectorizer.get_feature_names_out()
        
        if filtering_method == "variance":
            variances = np.var(dtm.toarray(), axis=0)
            lower, upper = np.percentile(variances, [5, 95])
            mask = (variances >= lower) & (variances <= upper)
        elif filtering_method == "term_frequency":
            sums = np.sum(dtm.toarray(), axis=0)
            lower, upper = np.percentile(sums, [5, 95])
            mask = (sums >= lower) & (sums <= upper)
        elif filtering_method == "tfidf":
            tfidf = TfidfTransformer().fit_transform(dtm)
            means = np.mean(tfidf.toarray(), axis=0)
            threshold = np.percentile(means, 20)
            mask = means >= threshold
        else:
            return {"patterns": [], "note": "invalid filtering method"}
            
        if not np.any(mask):
            return {"patterns": [], "note": "no terms survived filtering"}
            
        filtered_dtm = dtm[:, mask]
        filtered_terms = terms[mask]
        
        # Write transactional database manually to avoid DF2DB issues
        db_path = "temp_pami_db.txt"
        with open(db_path, "w") as f:
            for i in range(filtered_dtm.shape[0]):
                row = filtered_dtm[i].toarray()[0]
                items = [filtered_terms[j] for j in range(len(row)) if row[j] >= 1]
                if items:
                    f.write(" ".join(items) + "\n")
        
        patterns = []
        try:
            if algorithm == "fpgrowth":
                obj = FPGrowth(db_path, minSup=min_sup)
                obj.mine()
                patterns = obj.getPatterns()
            elif algorithm == "topk":
                obj = FAE(db_path, k=k)
                obj.mine()
                patterns = obj.getPatterns()
            elif algorithm == "maxfpgrowth":
                obj = MaxFPGrowth(db_path, minSup=min_sup)
                obj.mine()
                patterns = obj.getPatterns()
            else:
                return {"patterns": [], "note": "invalid algorithm"}
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)
            
        result_id = session.next_result_id("patterns")
        summary = {
            "result_id": result_id, 
            "category": category_name, 
            "n_patterns": len(patterns),
            "algorithm": algorithm
        }
        session.store_result("mine_patterns_tool", {"category_name": category_name, "filtering_method": filtering_method, "algorithm": algorithm}, summary)
        session.artifacts[f"patterns_{category_name}_{filtering_method}_{algorithm}"] = patterns
        
        return summary

    return [mine_patterns_tool]
