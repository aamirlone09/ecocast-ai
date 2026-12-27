import pytest

from database import db
from database.db import ValidationError

VALID = dict(name="Library", category="University", area_m2=5000, floors=3, occupancy=800)


def test_building_crud_roundtrip():
    bid = db.add_building(**VALID)
    b = db.get_building("Library")
    assert b["area_m2"] == 5000 and b["flat_rate"] == db.get_setting("default_flat_rate")
    db.update_building(bid, **{**VALID, "name": "Main Library", "tariff_mode": "tou", "peak_rate": 0.3})
    assert db.get_building("Main Library")["tariff_mode"] == "tou" and db.get_building("Library") is None
    db.delete_building(bid)
    assert db.list_buildings().empty


@pytest.mark.parametrize("change,msg", [
    ({"name": "  "}, "name is required"), ({"category": "Spaceship"}, "Category"), ({"area_m2": -5}, "area_m2"),
    ({"area_m2": "abc"}, "must be a number"), ({"floors": 0}, "floors"), ({"tariff_mode": "weird"}, "Tariff mode"),
    ({"flat_rate": -1}, "flat_rate"), ({"peak_start": 30}, "Peak hours")])
def test_building_validation(change, msg):
    with pytest.raises(ValidationError, match=msg):
        db.add_building(**{**VALID, **change})


def test_duplicate_names_rejected_case_insensitive():
    db.add_building(**VALID)
    with pytest.raises(ValidationError, match="already exists"):
        db.add_building(**{**VALID, "name": "LIBRARY"})


def test_update_missing_building_errors():
    with pytest.raises(ValidationError):
        db.update_building(999, **VALID)


def test_settings_defaults_override_and_reset():
    assert db.get_setting("emission_factor") == 0.40
    db.set_setting("emission_factor", 0.25)
    assert db.get_setting("emission_factor") == 0.25
    db.set_setting("assumptions", {"nonop_reduction": 0.3})
    a = db.get_setting("assumptions")
    assert a["nonop_reduction"] == 0.3 and a["baseload_reduction"] == 0.15   # merged with defaults
    with pytest.raises(ValidationError):
        db.set_setting("nonsense", 1)
    db.reset_settings()
    assert db.get_setting("emission_factor") == 0.40
