from schemadec.data import PRODUCT_SCHEMA
from schemadec.validate import errors, is_valid

GOOD = {"name": "lamp", "category": "home", "price": 9.5, "stock": 3, "tags": ["new"], "in_sale": False}


def test_good_record():
    assert is_valid(PRODUCT_SCHEMA, GOOD)


def test_each_kind_of_error_is_reported():
    cases = {
        "missing 'stock'": {k: v for k, v in GOOD.items() if k != "stock"},
        "unexpected key 'sku'": {**GOOD, "sku": "x"},
        "not in enum": {**GOOD, "category": "HOME"},
        "not a number": {**GOOD, "price": "$9.5"},
        "above maximum": {**GOOD, "stock": 900},
        "too many items": {**GOOD, "tags": ["new", "eco", "gift", "sale"]},
        "not a boolean": {**GOOD, "in_sale": 0},
        "too short": {**GOOD, "name": ""},
    }
    for expected, value in cases.items():
        errs = errors(PRODUCT_SCHEMA, value)
        assert any(expected in e for e in errs), (expected, errs)


def test_booleans_are_not_integers_and_enum_types_matter():
    assert not is_valid({"type": "integer"}, True)
    assert not is_valid({"enum": [1]}, True)
    assert is_valid({"type": "null"}, None)
