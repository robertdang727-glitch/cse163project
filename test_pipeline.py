import os
import pandas as pd
import numpy as np
from data_loader import load_and_clean_draft_data
from model_analyzer import train_xgboost, train_ridge

def test_data_loader():
    assert os.path.exists("/content/nbaplayersdraft.csv"), "Draft CSV missing"
    assert os.path.exists("/content/Players.csv"), "Players CSV missing"
    df = load_and_clean_draft_data()
    assert not df.empty, "Loaded DataFrame shouldn't be empty"
    assert "position" in df.columns, "Position resolution failed"
    print("✅ data_loader tests passed!")

def test_modeling():
    # Generate simulated mock data for isolated model testing
    mock_data = pd.DataFrame({
        "year": [2014, 2015, 2016, 2017] * 10,
        "nba_pra": np.random.rand(40) * 30,
        "college_bpm": np.random.rand(40) * 10,
        "college_ws_48": np.random.rand(40) * 2
    })
    train = mock_data[mock_data["year"] < 2017]
    test = mock_data[mock_data["year"] == 2017]
    
    mae, r2 = train_ridge(train, test)
    assert mae > 0, "MAE must be a positive value"
    print("✅ model_analyzer modeling tests passed!")

if __name__ == "__main__":
    test_data_loader()
    test_modeling()
