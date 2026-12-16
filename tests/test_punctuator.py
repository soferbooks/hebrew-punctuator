"""The punctuator's hands: marks are added round the right word and nothing else changes (marks.py), and a text's
style is read from the text itself (style.py)."""
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).parents[1]))
import marks  # noqa: E402
import style as styles  # noqa: E402

S = marks.Sign


def stops(*m):
    return [S(x) for x in m]


def test_a_mark_goes_after_the_word_its_nikud_and_its_bracket_and_before_the_tag():
    text = 'כֹּהֵן אָסוּר <small>הגה (טור) וע"ל סי\' ל</small>'
    assert [w.bare for w in marks.words(text)] == ["כהן", "אסור", "הגה", "(טור)", 'וע"ל', "סי'", "ל"]
    assert marks.add(text, stops("", ".", ":", ",", "", "", ":")) == 'כֹּהֵן אָסוּר. <small>הגה: (טור), וע"ל סי\' ל:</small>'


def test_a_mark_already_there_is_kept_and_not_doubled():
    assert marks.add("אחד, שנים שלשה: (כן.) לא", stops(".", ",", ".", ".", ".")) == "אחד, שנים, שלשה: (כן.) לא."


def test_quotations_close_before_the_stop_and_only_in_pairs():
    signs, lost = marks.paired([S(), S(":"), S(opens=True), S(".", closes=True), S(opens=True), S(".")])
    assert lost == [4]
    assert marks.add('הרמב"ם אמר לא תגנוב עוד כאן', signs) == 'הרמב"ם אמר: "לא תגנוב". עוד כאן.'


def test_a_dash_stands_alone_after_the_word():
    assert marks.add("זה <b>הכלל</b> כל", [S(), S(dash=True), S(".")]) == "זה <b>הכלל</b> – כל."


def test_a_wrong_count_is_refused():
    with pytest.raises(ValueError):
        marks.add("אחד שנים", stops("."))


def test_the_style_of_a_sefer():
    style = lambda s: dict(zip(styles.STYLE, styles.style_of([styles.lesson(s)])))
    old, modern = style("אמר רבי עקיבא. הכל צפוי: והרשות נתונה. ובטוב העולם נידון:"), style('למה? כי כתוב: "לא תגנב", והוא – לא ידע!')
    assert (old["comma"], old["question"], old["quotes"], old["colon_inside"]) == (0, 0, 0, 1)
    assert modern["comma"] == modern["question"] == modern["quotes"] == modern["dash"] == 1
    assert style('אמר הרמב"ם ז"ל, וכן הוא')["quotes"] == 0      # (gershayim are not quotation marks)


def test_a_quotation_closes_before_a_stop_that_was_there():
    assert marks.add("דכתיב לשום פאר: הגה", [S(":"), S(opens=True), S(closes=True), S(":")]) == 'דכתיב: "לשום פאר": הגה:'


def test_a_mark_is_put_right_under_the_nikud():
    text = "לִישָּׂא ב\"ד, כּוֹפִין <small>(טוּר)</small> אוֹתוֹ."
    assert marks.mend(text, 'לישא ב"ד, כופין', 'לישא, ב"ד כופין') == "לִישָּׂא, ב\"ד כּוֹפִין <small>(טוּר)</small> אוֹתוֹ."
    assert marks.mend(text, "(טור) אותו.", "(טור). אותו:") == "לִישָּׂא ב\"ד, כּוֹפִין <small>(טוּר).</small> אוֹתוֹ:"
    with pytest.raises(ValueError):
        marks.mend(text, "כופין", "כופים")
