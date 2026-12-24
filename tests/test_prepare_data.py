import json
import random

import pytest

from ingestion import prepare_data as pdp
from ingestion.load_raw import derive_columns
from tests.conftest import make_synthetic

SPEC_HOLDOUT_SHA = "15f7f5f710a7c3234e07f4655878cbf74d315df9ebdface4bb6af6654a688c7d"


def test_is_holdout_matches_spec_formula():
    import hashlib
    for sid in ["1991_3", "1991_719", "x"]:
        h = hashlib.sha256(f"20261223:{sid}".encode()).hexdigest()[:8]
        assert pdp.is_holdout(sid) == (int(h, 16) / 2**32 < 0.20)


def test_split_twice_same_ids_no_overlap_order_independent():
    ids = [f"1991_{i}" for i in range(5000)]
    dev1, hold1 = pdp.split_ids(ids)
    shuffled = ids[:]
    random.Random(1).shuffle(shuffled)
    dev2, hold2 = pdp.split_ids(shuffled)
    assert (dev1, hold1) == (dev2, hold2)
    assert not set(dev1) & set(hold1)
    assert set(dev1) | set(hold1) == set(ids)
    assert 0.17 < len(hold1) / len(ids) < 0.23


def test_holdout_hash_is_order_independent():
    assert pdp.holdout_hash(["b", "a"]) == pdp.holdout_hash(["a", "b"])


def test_schema_meta_uses_given_frame_only():
    dev = derive_columns(make_synthetic(300))
    codebook = json.loads(pdp.CODEBOOK_PATH.read_text(encoding="utf-8"))
    meta = pdp.build_schema_meta(dev, codebook)
    assert meta["ALLOWED_COLUMNS"] == pdp.ALLOWED_COLUMNS
    assert meta["columns"]["age"]["max"] == float(dev.age.max())
    assert meta["columns"]["age"]["quantiles"]["q50"] == float(dev.age.median())
    assert {lv["value"] for lv in meta["columns"]["male"]["levels"]} == {0, 1}
    assert meta["columns"]["pulse"]["unit"] == "mmHg"
    assert meta["stats_source"] == "nhanes3_dev"
    json.dumps(meta)  # serialisable


def test_allowed_columns_exclude_banned():
    banned = {"lnhba1c", "lnalp", "lnbun", "lncreat_umol", "albumin_gL", "creat_umol",
              "glucose_mmol", "lncreat", "lnuap", "lncrp", "meanbp", "weight", "height",
              "eligstat", "status", "time", "permth_int", "ucod_leading", "phpfast",
              "pregnant", "gender", "education", "ethnicity"}
    assert not banned & set(pdp.ALLOWED_COLUMNS)


@pytest.mark.realdata
def test_real_split_matches_spec():
    """Checks dev counts and holdout IDs only. Holdout values are never read in tests."""
    split = json.loads((pdp.ARTIFACTS / "split_ids.json").read_text())
    assert len(split["dev"]) == 10734 and len(split["holdout"]) == 2738
    assert pdp.holdout_hash(split["holdout"]) == SPEC_HOLDOUT_SHA
    import pandas as pd
    dev = pd.read_parquet(pdp.ARTIFACTS / "nhanes3_dev.parquet")
    assert len(dev) == 10734
    assert int(dev.event_allcause.sum()) == 3253
    assert int(dev.event_bioage.sum()) == 2107
