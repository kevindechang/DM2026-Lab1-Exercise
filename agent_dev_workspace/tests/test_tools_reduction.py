import pytest
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_reduction import make_tools

@pytest.fixture
def session():
    return SessionState()

@pytest.fixture
def premade_tools(session):
    tools, _ = load_workspace_tools("premade_tools", session)
    return tools

@pytest.fixture
def load_dataset(session, premade_tools):
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")
    load_dataset_tool.invoke({"file_path": "agent_dev/sample_fixture.csv", "text_column": "text", "label_column": "label"})
    # Build DTM for reduction tools
    from tools_dtm import make_tools as make_dtm_tools
    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})
    return session

def test_reduce_dimensions_pca(load_dataset):
    session = load_dataset
    tools = make_tools(session)
    reduce_tool = next(t for t in tools if t.name == "reduce_dimensions_tool")
    
    result = reduce_tool.invoke({"method": "pca", "n_components": 2, "random_state": 42})
    
    # Check known answer #7
    coords = session.artifacts[f"reduced_coords_{result['result_id']}"]
    expected_coords = np.array([
        [2.3669, 0.8871], [1.7039, 0.2642], [1.0408, -0.3587],
        [-2.0759, 1.0129], [-1.4554, 0.3405], [-0.8349, -0.3319],
        [-0.8349, -0.3319], [0.0894, -1.4822]
    ])
    assert np.allclose(coords, expected_coords, atol=1e-3)
    assert np.allclose(result["explained_variance_ratio"], [0.7532, 0.1965], atol=1e-3)
    assert isinstance(session.pending_figure, plt.Figure)

def test_binarize_labels(session):
    # Test 2-class
    session.dataframe = pd.DataFrame({"label": ["catA", "catB", "catA"]})
    tools = make_tools(session)
    binarize_tool = next(t for t in tools if t.name == "binarize_labels_tool")
    
    res2 = binarize_tool.invoke({})
    assert res2["shape"] == (3, 1)
    
    # Test 3-class
    session.dataframe = pd.DataFrame({"label": ["catA", "catB", "catC"]})
    res3 = binarize_tool.invoke({})
    assert res3["shape"] == (3, 3)
    assert set(res3["classes"]) == {"catA", "catB", "catC"}
