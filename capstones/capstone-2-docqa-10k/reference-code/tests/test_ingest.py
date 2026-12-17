from pathlib import Path

from docqa.ingest import html_to_text, parse_filing

FIXTURE = Path(__file__).parent / "fixtures" / "ACME_2025.htm"


def test_hidden_xbrl_and_page_numbers_removed():
    text = html_to_text(FIXTURE.read_text())
    assert "HiddenFactThatShouldNotAppear" not in text
    assert "\n3\n" not in text


def test_sections_come_from_body_not_table_of_contents():
    sections = {d["section"]: d for d in parse_filing(FIXTURE)}
    assert set(sections) == {"Item 1", "Item 1A", "Item 7"}            # 1B ("None.") is skipped
    assert sections["Item 1A"]["text"].startswith("Our business depends")
    assert "Item 1B" not in sections["Item 1A"]["text"]
    assert "24%" in sections["Item 7"]["text"]
    assert sections["Item 7"]["ticker"] == "ACME" and sections["Item 7"]["fiscal_year"] == 2025
