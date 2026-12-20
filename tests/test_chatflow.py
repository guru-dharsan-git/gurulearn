import json

import pandas as pd
import pytest

from gurulearn import FlowBot


@pytest.fixture
def bot(tmp_path):
    df = pd.DataFrame({
        "category": ["Electronics", "Electronics", "Clothing", "Clothing"],
        "brand": ["Apple", "Samsung", "Nike", "Adidas"],
        "year": [2020, 2021, 2020, 2022],
        "price": [999, 899, 120, 110],
    }, index=[5, 5, 7, 7])  # duplicate index labels on purpose
    b = FlowBot(df, data_dir=tmp_path)
    b.add("category", "Pick a category").add("year", "Pick a year").finish("brand", "price")
    return b


def test_first_empty_message_shows_first_prompt(bot):
    r = bot.process("u1", "")
    assert r["message"] == "Pick a category"
    assert r["suggestions"] == ["Electronics", "Clothing"]


def test_full_flow_with_numeric_column(bot, tmp_path):
    bot.process("u1", "")
    r = bot.process("u1", "  electronics ")
    assert r["message"] == "Pick a year"
    assert r["suggestions"] == ["2020", "2021"]
    r = bot.process("u1", "2021")
    assert r["completed"]
    assert r["results"] == [{"brand": "Samsung", "price": 899}]
    saved = json.loads((tmp_path / "u1.json").read_text(encoding="utf-8"))
    assert saved["selections"] == {"category": "electronics", "year": "2021"}


def test_invalid_option_is_rejected(bot):
    bot.process("u1", "")
    r = bot.process("u1", "Books")
    assert r["message"].startswith("Invalid option")
    assert bot.get_session_data("u1")["step"] == 0


def test_user_id_cannot_escape_data_dir(bot, tmp_path):
    bot.data_dir = tmp_path / "a" / "b"
    bot.process("../../evil", "Clothing")
    bot.process("../../evil", "2022")
    assert list(bot.data_dir.glob("*.json"))
    assert not (tmp_path / "evil.json").exists()


def test_personal_info_then_flow(bot):
    bot.add_personal_info("name", "Your name?")
    assert bot.process("u2", "")["message"] == "Your name?"
    assert bot.process("u2", "Ana")["message"] == "Pick a category"
    assert bot.get_session_data("u2")["personal_info"] == {"name": "Ana"}
