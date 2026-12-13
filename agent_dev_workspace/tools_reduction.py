import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP
from sklearn.preprocessing import LabelBinarizer
from langchain_core.tools import tool

def make_tools(session):
    @tool
    def reduce_dimensions_tool(
        method: str = "pca",
        n_components: int = 2,
        perplexity: float = 30.0,
        n_neighbors: int = 15,
        random_state: int = 42
    ):
        """
        Reduces the dimensionality of the feature matrix using PCA, t-SNE, or UMAP.
        
        Args:
            method: The reduction method to use ("pca", "tsne", or "umap").
            n_components: Number of dimensions to reduce to.
            perplexity: Perplexity for t-SNE.
            n_neighbors: Number of neighbors for UMAP.
            random_state: Seed for reproducibility.
        """
        if session.feature_matrix is None:
            return {"error": "Feature matrix not found. Build DTM first."}

        data = session.feature_matrix.toarray()
        
        if method == "pca":
            reducer = PCA(n_components=n_components, random_state=random_state)
            coords = reducer.fit_transform(data)
            metrics = {"explained_variance_ratio": reducer.explained_variance_ratio_.tolist()}
        elif method == "tsne":
            reducer = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
            coords = reducer.fit_transform(data)
            metrics = {}
        elif method == "umap":
            reducer = UMAP(n_components=n_components, n_neighbors=n_neighbors, random_state=random_state)
            coords = reducer.fit_transform(data)
            metrics = {}
        else:
            return {"error": f"Unknown method: {method}"}

        # Store results
        result_id = session.next_result_id(f"reduction_{method}")
        session.artifacts[f"reduced_coords_{result_id}"] = coords
        
        # Plotting
        fig, ax = plt.subplots(figsize=(8, 6))
        df_plot = pd.DataFrame(coords, columns=["Dim1", "Dim2"])
        df_plot["category"] = session.dataframe["category_name"].values
        sns.scatterplot(data=df_plot, x="Dim1", y="Dim2", hue="category", ax=ax)
        ax.set_title(f"{method.upper()} Reduction")
        session.pending_figure = fig
        
        summary = {
            "result_id": result_id,
            "method": method,
            "shape": coords.shape,
            **metrics
        }
        session.store_result("reduce_dimensions_tool", {"method": method}, summary)
        return summary

    @tool
    def binarize_labels_tool():
        """
        One-hot encodes the category labels using LabelBinarizer.
        """
        if session.dataframe is None:
            return {"error": "Dataset not loaded."}
            
        # Determine label column
        labels = None
        if "label" in session.dataframe.columns:
            labels = session.dataframe["label"]
        elif "category_name" in session.dataframe.columns:
            labels = session.dataframe["category_name"]
        elif session.labels is not None:
            labels = session.labels
        else:
            return {"error": "Dataset not loaded or label column missing."}
            
        lb = LabelBinarizer()
        binarized = lb.fit_transform(labels)
        
        session.artifacts["binarized_labels"] = binarized
        session.artifacts["label_classes"] = lb.classes_.tolist()
        
        result_id = session.next_result_id("binarize")
        summary = {
            "result_id": result_id,
            "classes": lb.classes_.tolist(),
            "shape": binarized.shape,
            "sample": binarized[:5].tolist()
        }
        session.store_result("binarize_labels_tool", {}, summary)
        return summary

    return [reduce_dimensions_tool, binarize_labels_tool]
