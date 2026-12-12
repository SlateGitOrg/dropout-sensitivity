from dropout_sensitivity.cli import main
from dropout_sensitivity.report import analyse, format_report

from .conftest import clean


def test_analyse_prints_every_method_the_grid_and_the_tipping_delta(capsys):
    assert main(["analyse", "--seed", "4", "--m", "10"]) == 0
    out = clean(capsys.readouterr().out)
    for label in ("completers", "LOCF", "MAR-MI", "J2R", "Tipping delta:"):
        assert label in out
    assert "Trial: 420 patients, MNAR dropout, seed 4, M = 10 imputations" in out
    assert "Delta-adjusted MAR imputation" in out


def test_grid_rows_in_the_output_are_the_report_rows():
    report = analyse(4, 8)
    text = format_report(report)
    lines = text.splitlines()
    assert len(report.grid) == 21
    assert "  0.000    -0.431   0.0000" in lines
    assert "  1.000    -0.226   0.0011" in lines
    assert "  1.400    -0.144   0.0498" in lines
    assert "  2.000    -0.020   0.8064" in lines
    assert lines[-1] == "Tipping delta: 1.401 percentage points of HbA1c"


def test_m_below_two_is_an_error(capsys):
    assert main(["analyse", "--m", "1"]) == 2
    assert "--m must be at least 2" in capsys.readouterr().err


def test_mechanism_flag_switches_the_dropout_mechanism(capsys):
    main(["analyse", "--seed", "4", "--m", "5", "--mechanism", "mar"])
    assert "MAR dropout" in clean(capsys.readouterr().out)
