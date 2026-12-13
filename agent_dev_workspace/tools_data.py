import pandas as pd
import nltk
import os
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Optional
from langchain_core.tools import tool

# Ensure punkt is available for nltk tokenization
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)


def make_tools(session):
    """
    Factory function to construct data management tools bound to the given session.
    """

    @tool
    def tokenize_tool(column_name: str = "text") -> Dict[str, Any]:
        """Tokenize document text in the working DataFrame into unigram tokens using NLTK.

        Applies lowercase conversion and NLTK word_tokenize to each document's text,
        storing the resulting list of tokens in session.dataframe['unigrams'] and
        session.artifacts['unigrams']. Handles missing or non-string values gracefully.

        Args:
            column_name: The column in session.dataframe containing text to tokenize. Defaults to 'text'.

        Returns:
            Dict containing result summary (result_id, status, document_count, sample_tokens).
        """
        if session.dataframe is None:
            return {"status": "error", "error": "No dataset loaded in session."}

        if column_name not in session.dataframe.columns:
            return {"status": "error", "error": f"Column '{column_name}' not found."}

        result_id = session.next_result_id("tokenize")

        tokens_list: List[List[str]] = []
        for text_val in session.dataframe[column_name]:
            if pd.isna(text_val) or not isinstance(text_val, str) or not text_val.strip():
                tokens_list.append([])
            else:
                tokens = nltk.word_tokenize(text_val.lower())
                tokens_list.append(tokens)

        session.dataframe["unigrams"] = tokens_list
        session.artifacts["unigrams"] = tokens_list

        summary = {
            "result_id": result_id,
            "status": "success",
            "document_count": len(tokens_list),
            "sample_tokens": tokens_list[:3] if tokens_list else []
        }

        session.store_result("tokenize_tool", {"column_name": column_name}, summary)
        return summary

    @tool
    def list_files_tool(subdirectory: str = ".") -> Dict[str, Any]:
        """Lists files and directories in the specified workspace subdirectory.

        Args:
            subdirectory: The path to list, relative to the workspace root.

        Returns:
            Dict containing lists of files and directories found.
        """
        try:
            items = os.listdir(subdirectory)
            files = [f for f in items if os.path.isfile(os.path.join(subdirectory, f))]
            dirs = [f for f in items if os.path.isdir(os.path.join(subdirectory, f))]
            summary = {"result_id": session.next_result_id("list_files"), "files": files, "directories": dirs}
            session.store_result("list_files_tool", {"subdirectory": subdirectory}, summary)
            return summary
        except Exception as e:
            return {"status": "error", "error": str(e)}

    @tool
    def inspect_data_tool(n: int = 5) -> Dict[str, Any]:
        """Peeks at the first n rows of the working DataFrame.

        Args:
            n: Number of rows to display.

        Returns:
            Dict containing preview data, shape, and category counts if applicable.
        """
        if session.dataframe is None:
            return {"status": "error", "error": "No dataset loaded."}
        
        df = session.dataframe
        summary = {
            "result_id": session.next_result_id("inspect"),
            "shape": df.shape,
            "columns": list(df.columns),
            "preview": df.head(n).to_dict(orient="records")
        }
        if "category_name" in df.columns:
            summary["category_counts"] = df["category_name"].value_counts().to_dict()
        
        session.store_result("inspect_data_tool", {"n": n}, summary)
        return summary

    @tool
    def check_missing_tool(column_name: str = "text") -> Dict[str, Any]:
        """Checks for missing or empty text values in the specified column.

        Args:
            column_name: The column to check.

        Returns:
            Dict containing the count of missing/empty rows.
        """
        if session.dataframe is None:
            return {"status": "error", "error": "No dataset loaded."}
        
        col = session.dataframe[column_name]
        missing = col.isna() | (col.astype(str).str.strip() == "")
        count = int(missing.sum())
        summary = {"result_id": session.next_result_id("missing"), "missing_count": count}
        session.store_result("check_missing_tool", {"column_name": column_name}, summary)
        return summary

    @tool
    def check_duplicates_tool(drop: bool = False) -> Dict[str, Any]:
        """Checks for duplicate documents and optionally drops them.

        Args:
            drop: If True, drops all copies of duplicated rows (keep=False).

        Returns:
            Dict containing the number of duplicates found.
        """
        if session.dataframe is None:
            return {"status": "error", "error": "No dataset loaded."}
        
        dupes = session.dataframe.duplicated(subset=["text"], keep=False)
        count = int(dupes.sum())
        if drop:
            session.dataframe.drop_duplicates(subset=["text"], keep=False, inplace=True)
        
        summary = {"result_id": session.next_result_id("duplicates"), "duplicate_count": count}
        session.store_result("check_duplicates_tool", {"drop": drop}, summary)
        return summary

    @tool
    def sample_data_tool(n: int, random_state: Optional[int] = None) -> Dict[str, Any]:
        """Subsamples the working DataFrame.

        Args:
            n: Number of rows to sample.
            random_state: Seed for reproducibility.

        Returns:
            Dict containing the sampled rows.
        """
        if session.dataframe is None:
            return {"status": "error", "error": "No dataset loaded."}
        
        sampled = session.dataframe.sample(n=n, random_state=random_state)
        summary = {"result_id": session.next_result_id("sample"), "sampled_rows": len(sampled)}
        session.store_result("sample_data_tool", {"n": n, "random_state": random_state}, summary)
        return summary

    @tool
    def describe_data_tool() -> Dict[str, Any]:
        """Describes text length statistics and plots a box plot by category.

        Returns:
            Dict containing descriptive statistics.
        """
        if session.dataframe is None:
            return {"status": "error", "error": "No dataset loaded."}
        
        df = session.dataframe.copy()
        df["text_length"] = df["text"].apply(len)
        stats = df["text_length"].describe().to_dict()
        
        fig, ax = plt.subplots()
        sns.boxplot(data=df, x="category_name", y="text_length", ax=ax)
        session.pending_figure = fig
        
        summary = {"result_id": session.next_result_id("describe"), "stats": stats}
        session.store_result("describe_data_tool", {}, summary)
        return summary

    return [tokenize_tool, list_files_tool, inspect_data_tool, check_missing_tool, check_duplicates_tool, sample_data_tool, describe_data_tool]
