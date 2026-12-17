from src.query_parse import parse_query


def test_parse_gender_and_colour():
    p = parse_query("red dress for women")
    assert p.gender == "women"
    assert p.base_colour == "red"
    assert p.filters() == {"gender": "women", "baseColour": "red"}


def test_parse_season_synonym():
    p = parse_query("autumn jacket")
    assert p.season == "fall"


def test_parse_no_attributes():
    p = parse_query("hello world")
    assert p.filters() == {}


def test_parse_article_type():
    p = parse_query("men casual shoes", article_types=["Casual Shoes", "Sports Shoes"])
    assert p.article_type == "Casual Shoes"