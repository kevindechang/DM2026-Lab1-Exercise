import pytest
import pandas as pd
import numpy as np
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_filtering import make_tools

@pytest.fixture
def session():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    
    # Build DTM to satisfy dependencies
    from tools_dtm import make_tools as make_dtm_tools
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})
    
    # Set labels as required by the pipeline
    session.set_labels(session.dataframe["category_name"].values)
    
    return session

def test_variance_filter_tool(session):
    tools = make_tools(session)
    variance_filter_tool = next(t for t in tools if t.name == "variance_filter_tool")
    
    result = variance_filter_tool.invoke({"threshold": 0.15})
    
    # Check summary
    assert result["n_terms"] == 5
    assert result["n_flagged"] == 1
    
    # Check full_report
    report = session.results_store[result["result_id"]]["full_report"]
    assert report.columns[0] == "term"
    assert report.columns[1] == "variance"
    
    # Check known values (Answer #5)
    assert report.loc[report["term"] == "alpha", "variance"].iloc[0] == pytest.approx(1.1875)
    assert report.loc[report["term"] == "always", "variance"].iloc[0] == pytest.approx(0.109375)
    assert report.loc[report["term"] == "beta", "variance"].iloc[0] == pytest.approx(0.234375)
    assert report.loc[report["term"] == "delta", "variance"].iloc[0] == pytest.approx(0.25)
    assert report.loc[report["term"] == "gamma", "variance"].iloc[0] == pytest.approx(1.109375)

def test_pearson_filter_tool(session):
    tools = make_tools(session)
    pearson_filter_tool = next(t for t in tools if t.name == "pearson_filter_tool")
    
    result = pearson_filter_tool.invoke({"target_class": "catB"})
    
    report = session.results_store[result["result_id"]]["full_report"]
    assert report.columns[0] == "term"
    assert report.columns[1] == "pearson_r"
    
    # Check known values (Answer #6)
    assert report.loc[report["term"] == "alpha", "pearson_r"].iloc[0] == pytest.approx(-0.6882, abs=1e-3)
    assert report.loc[report["term"] == "always", "pearson_r"].iloc[0] == pytest.approx(0.3780, abs=1e-3)
    assert report.loc[report["term"] == "beta", "pearson_r"].iloc[0] == pytest.approx(-0.7746, abs=1e-3)
    assert report.loc[report["term"] == "delta", "pearson_r"].iloc[0] == pytest.approx(1.0000, abs=1e-3)
    assert report.loc[report["term"] == "gamma", "pearson_r"].iloc[0] == pytest.approx(0.8307, abs=1e-3)

def test_spearman_filter_tool(session):
    tools = make_tools(session)
    spearman_filter_tool = next(t for t in tools if t.name == "spearman_filter_tool")
    
    result = spearman_filter_tool.invoke({"target_class": "catB"})
    
    report = session.results_store[result["result_id"]]["full_report"]
    assert report.columns[0] == "term"
    assert report.columns[1] == "spearman_r"
    
    # Check known values (Answer #6)
    assert report.loc[report["term"] == "alpha", "spearman_r"].iloc[0] == pytest.approx(-0.7500, abs=1e-3)
    assert report.loc[report["term"] == "always", "spearman_r"].iloc[0] == pytest.approx(0.3780, abs=1e-3)
    assert report.loc[report["term"] == "beta", "spearman_r"].iloc[0] == pytest.approx(-0.7746, abs=1e-3)
    assert report.loc[report["term"] == "delta", "spearman_r"].iloc[0] == pytest.approx(1.0000, abs=1e-3)
    assert report.loc[report["term"] == "gamma", "spearman_r"].iloc[0] == pytest.approx(0.9363, abs=1e-3)
