import pytest
import numpy as np
import matplotlib.pyplot as plt
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_exploration import make_tools

# Helper to load the fixture and build the DTM
def setup_session():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    
    # Load fixture
    load_dataset_tool.invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    
    # Build DTM (using a simple implementation for the test setup)
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer = CountVectorizer()
    matrix = vectorizer.fit_transform(session.dataframe["text"])
    session.feature_matrix = matrix
    session.feature_names = vectorizer.get_feature_names_out().tolist()
    
    return session

def test_cosine_similarity_tool():
    session = setup_session()
    tools = make_tools(session)
    cosine_tool = next(t for t in tools if t.name == "cosine_similarity_tool")
    
    # Known answers from TEST_FIXTURE.md #16
    # 0 vs 1: 0.9847
    # 0 vs 3: 0.0909
    # 3 vs 4: 0.9847
    # 0 vs 7: 0.0
    
    assert pytest.approx(cosine_tool.invoke({"doc_index_a": 0, "doc_index_b": 1})["similarity"], abs=1e-3) == 0.9847
    assert pytest.approx(cosine_tool.invoke({"doc_index_a": 0, "doc_index_b": 3})["similarity"], abs=1e-3) == 0.0909
    assert pytest.approx(cosine_tool.invoke({"doc_index_a": 3, "doc_index_b": 4})["similarity"], abs=1e-3) == 0.9847
    assert pytest.approx(cosine_tool.invoke({"doc_index_a": 0, "doc_index_b": 7})["similarity"], abs=1e-3) == 0.0

def test_feature_correlation_matrix_tool():
    session = setup_session()
    tools = make_tools(session)
    corr_tool = next(t for t in tools if t.name == "feature_correlation_matrix_tool")
    
    result = corr_tool.invoke({"top_n": 20})
    
    # Verify heatmap is set
    assert isinstance(session.pending_figure, plt.Figure)
    
    # Verify known answers from TEST_FIXTURE.md #19
    # Terms: alpha, gamma, delta, beta, always
    # alpha/beta: 0.8885
    # gamma/delta: 0.8307
    
    matrix = np.array(result["correlation_matrix"])
    terms = result["selected_terms"]
    
    idx_alpha = terms.index("alpha")
    idx_beta = terms.index("beta")
    idx_gamma = terms.index("gamma")
    idx_delta = terms.index("delta")
    
    assert pytest.approx(matrix[idx_alpha, idx_beta], abs=1e-3) == 0.8885
    assert pytest.approx(matrix[idx_gamma, idx_delta], abs=1e-3) == 0.8307
