import pandas as pd
import main

def test_main_writes_all_runs(data_folder, tmp_path, monkeypatch):
    # Runs the whole generator with a small number of scenarios
    parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0)
    parameters["NoOfPaths"] = 10
    parameters["NoOfSteps"] = 12
    parameters.to_csv(data_folder / "Parameters.csv")
    monkeypatch.setattr(main, "DATA_FOLDER", str(data_folder))
    monkeypatch.setattr(main, "REPOSITORY_ROOT", str(tmp_path))

    main.main()

    output = pd.read_csv(tmp_path / "output" / "run.csv", index_col=[0, 1])
    assert output.shape == (30, 13)
    assert list(output.index.unique("Run")) == ["HW-11", "BS-22", "V-33"]
    assert output.notna().all().all()
