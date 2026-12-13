import pytest
import numpy as np
import matplotlib.pyplot as plt
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_data import make_tools

@pytest.fixture
def session():
    return SessionState()

@pytest.fixture
def setup_data(session):
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    return session

def test_tokenize_tool_known_answer_10(session, setup_data):
    data_tools = make_tools(session)
    tokenize_tool = next(t for t in data_tools if t.name == "tokenize_tool")
    res = tokenize_tool.invoke({"column_name": "text"})
    assert res["status"] == "success"
    expected_tokens = [
        ["always", "alpha", "alpha", "alpha", "beta"],
        ["always", "alpha", "alpha", "beta"],
        ["always", "alpha", "beta"],
        ["always", "gamma", "gamma", "gamma", "delta"],
        ["always", "gamma", "gamma", "delta"],
        ["always", "gamma", "delta"],
        ["always", "gamma", "delta"],
        []
    ]
    assert session.dataframe["unigrams"].tolist() == expected_tokens

def test_list_files_tool(session):
    data_tools = make_tools(session)
    list_files_tool = next(t for t in data_tools if t.name == "list_files_tool")
    res = list_files_tool.invoke({"subdirectory": "agent_dev"})
    assert "sample_fixture.csv" in res["files"]

def test_inspect_data_tool(session, setup_data):
    data_tools = make_tools(session)
    inspect_data_tool = next(t for t in data_tools if t.name == "inspect_data_tool")
    res = inspect_data_tool.invoke({"n": 2})
    assert res["shape"] == (8, 3)
    assert "text" in res["columns"]
    assert len(res["preview"]) == 2

def test_check_missing_tool(session, setup_data):
    data_tools = make_tools(session)
    check_missing_tool = next(t for t in data_tools if t.name == "check_missing_tool")
    res = check_missing_tool.invoke({"column_name": "text"})
    assert res["missing_count"] == 1

def test_check_duplicates_tool(session, setup_data):
    data_tools = make_tools(session)
    check_duplicates_tool = next(t for t in data_tools if t.name == "check_duplicates_tool")
    res = check_duplicates_tool.invoke({"drop": True})
    assert res["duplicate_count"] == 2
    assert len(session.dataframe) == 6

def test_sample_data_tool(session, setup_data):
    data_tools = make_tools(session)
    sample_data_tool = next(t for t in data_tools if t.name == "sample_data_tool")
    res = sample_data_tool.invoke({"n": 4, "random_state": 42})
    assert res["sampled_rows"] == 4

def test_describe_data_tool(session, setup_data):
    data_tools = make_tools(session)
    describe_data_tool = next(t for t in data_tools if t.name == "describe_data_tool")
    res = describe_data_tool.invoke({})
    assert np.isclose(res["stats"]["mean"], 19.875)
    assert session.pending_figure is not None
    assert isinstance(session.pending_figure, plt.Figure)
