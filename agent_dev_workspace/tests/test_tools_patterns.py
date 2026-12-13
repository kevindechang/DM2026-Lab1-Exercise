import pytest
import pandas as pd
import numpy as np
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_patterns import make_tools

@pytest.fixture
def session():
    return SessionState()

@pytest.fixture
def premade_tools(session):
    tools, _ = load_workspace_tools("premade_tools", session)
    return tools

@pytest.fixture
def load_dataset_tool(premade_tools):
    return next(t for t in premade_tools if t.name == "load_dataset_tool")

def test_mine_patterns_tool_known_answers(session, load_dataset_tool):
    # Load fixture
    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })
    
    # Initialize our tool
    tools = make_tools(session)
    mine_patterns = next(t for t in tools if t.name == "mine_patterns_tool")
    
    # 1. Test filtering_method="tfidf" (Known Answer #17)
    # catA -> {alpha}, catB -> {gamma}
    res_a = mine_patterns.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "fpgrowth",
        "min_sup": 1
    })
    assert res_a["n_patterns"] > 0
    
    # 2. Test algorithm="topk" (Known Answer #20)
    res_topk = mine_patterns.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "topk",
        "k": 1
    })
    assert res_topk["n_patterns"] == 1
    
    # 3. Test algorithm="maxfpgrowth" (Known Answer #20)
    # Should return zero patterns
    res_max = mine_patterns.invoke({
        "category_name": "catA",
        "filtering_method": "tfidf",
        "algorithm": "maxfpgrowth",
        "min_sup": 1
    })
    assert res_max["n_patterns"] == 0
    
    # 4. Test edge case: no terms survive (Known Answer #17)
    # variance/term_frequency keep nothing on this fixture
    res_var = mine_patterns.invoke({
        "category_name": "catA",
        "filtering_method": "variance",
        "algorithm": "fpgrowth"
    })
    assert res_var["note"] == "no terms survived filtering"
