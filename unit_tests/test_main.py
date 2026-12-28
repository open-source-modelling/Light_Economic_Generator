import pytest
import pandas as pd
import main

def test_main_writes_all_runs(data_folder, tmp_path, monkeypatch):
    # Runs the whole generator with a small number of scenarios
    parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0)
    parameters["NoOfPaths"] = 10
    parameters["NoOfSteps"] = 12
    parameters.to_csv(data_folder / "Parameters.csv")
    monkeypatch.setattr(main, "REPOSITORY_ROOT", str(tmp_path))

    main.main()

    output = pd.read_csv(tmp_path / "output" / "run.csv", index_col=[0, 1, 2])
    assert output.shape == (30, 13)
    assert list(output.index.droplevel("Scenario_number").unique()) == [("HW-11", "I"), ("BS-22", "I"), ("V-33", "D")]
    assert output.notna().all().all()

def test_scenarios_do_not_depend_on_the_curves_file(data_folder, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "REPOSITORY_ROOT", str(tmp_path))
    parameters = pd.read_csv(data_folder / "Parameters.csv", index_col=0)
    parameters["NoOfPaths"], parameters["NoOfSteps"] = 10, 12
    outputs = []
    for table in [parameters, parameters.assign(selected_curves_file=None), parameters.drop(columns="selected_curves_file")]:
        table.to_csv(data_folder / "Parameters.csv")
        main.main()
        outputs.append((tmp_path / "output" / "run.csv").read_bytes())
    assert outputs[0] == outputs[1] == outputs[2]

def test_output_file_is_checked_before_simulation(data_folder, tmp_path, monkeypatch):
    # A folder with the name of the output file cannot be written to, like a file open in Excel
    (tmp_path / "output" / "run.csv").mkdir(parents=True)
    monkeypatch.setattr(main, "REPOSITORY_ROOT", str(tmp_path))
    monkeypatch.setattr(main, "read_model_input", lambda run_id: pytest.fail("A run was started before the check"))
    with pytest.raises(PermissionError, match="Cannot write to"):
        main.main()
