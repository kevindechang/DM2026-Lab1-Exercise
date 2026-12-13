import numpy as np
import pandas as pd
from scipy import stats
from langchain_core.tools import tool
from typing import List

def make_tools(session):
    def _get_labels():
        if session.labels is not None:
            return np.asarray(session.labels, dtype=str)
        elif 'category_name' in session.dataframe.columns:
            return session.dataframe['category_name'].astype(str).to_numpy()
        else:
            return session.dataframe['label'].astype(str).to_numpy()

    @tool
    def variance_filter_tool(threshold: float = 0.15):
        """
        Flags near-constant terms by variance for removal.
        
        Args:
            threshold (float): Variance threshold below which terms are flagged.
        """
        matrix = session.feature_matrix
        feature_names = session.feature_names
        
        mean = np.array(matrix.mean(axis=0)).flatten()
        mean_sq = np.array(matrix.power(2).mean(axis=0)).flatten()
        variances = mean_sq - mean**2
        
        df_report = pd.DataFrame({
            "term": feature_names,
            "variance": variances
        }).sort_values(by="variance", ascending=False)
        
        flagged = df_report[df_report["variance"] < threshold]
        
        top_terms = [(row.term, round(row.variance, 4)) for _, row in df_report.head(10).iterrows()]
        
        summary = {
            "result_id": session.next_result_id("variance_filter"),
            "n_terms": len(feature_names),
            "n_flagged": len(flagged),
            "threshold": threshold,
            "top_terms": top_terms
        }
        
        session.store_result("variance_filter_tool", {"threshold": threshold}, summary, full_report=df_report)
        return summary

    @tool
    def pearson_filter_tool(target_class: str):
        """
        Pearson correlation between a term's count and a target class.
        
        Args:
            target_class (str): The category to correlate against (one-vs-rest).
        """
        matrix = session.feature_matrix
        feature_names = session.feature_names
        labels = (_get_labels() == str(target_class)).astype(float)
        
        # Vectorized Pearson correlation: r = cov(X, Y) / (std(X) * std(Y))
        X = matrix.toarray()
        Y = labels
        
        X_mean = X.mean(axis=0)
        Y_mean = Y.mean()
        
        X_centered = X - X_mean
        Y_centered = Y - Y_mean
        
        numerator = np.dot(X_centered.T, Y_centered)
        denominator = np.sqrt(np.sum(X_centered**2, axis=0)) * np.sqrt(np.sum(Y_centered**2))
        
        # Avoid division by zero for constant columns
        corrs = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
        
        df_report = pd.DataFrame({
            "term": feature_names,
            "pearson_r": corrs
        })
        df_report["abs_r"] = df_report["pearson_r"].abs()
        df_report = df_report.sort_values(by="abs_r", ascending=False).drop(columns=["abs_r"])
        
        top_terms = [(row.term, round(row.pearson_r, 4)) for _, row in df_report.head(10).iterrows()]
        
        summary = {
            "result_id": session.next_result_id("pearson_filter"),
            "target_class": target_class,
            "top_terms": top_terms
        }
        
        session.store_result("pearson_filter_tool", {"target_class": target_class}, summary, full_report=df_report)
        return summary

    @tool
    def spearman_filter_tool(target_class: str):
        """
        Spearman correlation between a term's count and a target class.
        
        Args:
            target_class (str): The category to correlate against (one-vs-rest).
        """
        matrix = session.feature_matrix
        feature_names = session.feature_names
        labels = (_get_labels() == str(target_class)).astype(int)
        
        corrs = []
        for i in range(matrix.shape[1]):
            col = np.array(matrix[:, i].todense()).flatten()
            if np.std(col) == 0:
                corrs.append(0.0)
            else:
                r, _ = stats.spearmanr(col, labels)
                corrs.append(r if not np.isnan(r) else 0.0)
        
        df_report = pd.DataFrame({
            "term": feature_names,
            "spearman_r": corrs
        })
        df_report["abs_r"] = df_report["spearman_r"].abs()
        df_report = df_report.sort_values(by="abs_r", ascending=False).drop(columns=["abs_r"])
        
        top_terms = [(row.term, round(row.spearman_r, 4)) for _, row in df_report.head(10).iterrows()]
        
        summary = {
            "result_id": session.next_result_id("spearman_filter"),
            "target_class": target_class,
            "top_terms": top_terms
        }
        
        session.store_result("spearman_filter_tool", {"target_class": target_class}, summary, full_report=df_report)
        return summary

    return [variance_filter_tool, pearson_filter_tool, spearman_filter_tool]
