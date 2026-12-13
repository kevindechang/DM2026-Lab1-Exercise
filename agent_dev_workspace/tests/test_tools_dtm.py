import pytest
import numpy as np
import pandas as pd
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools

# Helper to load the premade load_dataset_tool
def get_load_dataset_tool(session):
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    return next(t for t in premade_tools if t.name == "load_dataset_tool")

def test_dtm_tools():
    session = SessionState()
    load_dataset_tool = get_load_dataset_tool(session)
    dtm_tools = make_tools(session)
    
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    term_frequency_tool = next(t for t in dtm_tools if t.name == "term_frequency_tool")
    dtm_heatmap_tool = next(t for t in dtm_tools if t.name == "dtm_heatmap_tool")
    
    # 1. Load data
    load_dataset_tool.invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    
    # 2. Test build_dtm_tool (Known Answer #4)
    dtm_summary = build_dtm_tool.invoke({"ngram_range": [1, 1]})
    assert dtm_summary["non_zero"] == 21
    assert dtm_summary["total_elements"] == 40
    assert dtm_summary["sparsity_pct"] == pytest.approx(47.5)
    assert "count_vectorizer" in session.artifacts
    assert len(session.feature_names) == 5
    
    # 3. Test term_frequency_tool (Known Answer #14)
    tf_summary = term_frequency_tool.invoke({})
    # Retrieve the full_report from the store
    tf_report = session.results_store[tf_summary["result_id"]]["full_report"]
    
    expected_freqs = {
        "alpha": 6,
        "always": 7,
        "beta": 3,
        "delta": 4,
        "gamma": 7
    }
    for term, expected in expected_freqs.items():
        actual = tf_report.loc[tf_report["term"] == term, "frequency"].values[0]
        assert actual == expected
        
    # 4. Test dtm_heatmap_tool (Known Answer #21)
    # Test full slice (defaults)
    heatmap_summary = dtm_heatmap_tool.invoke({})
    assert heatmap_summary["slice_shape"] == (8, 5)
    assert session.pending_figure is not None
    
    # Test specific slice
    slice_summary = dtm_heatmap_tool.invoke({"n_terms": 2, "n_documents": 3})
    assert slice_summary["slice_shape"] == (3, 2)
    assert slice_summary["slice_values"] == [[3, 1], [2, 1], [1, 1]]
    assert session.pending_figure is not None
