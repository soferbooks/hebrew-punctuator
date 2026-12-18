# Hebrew Punctuator

Adds punctuation to sefarim: commas, periods, colons and, when wanted, question marks, quotation marks and dashes.
It runs on your own computer, free, with no online service. 8,600 words take under a minute on a graphics card (slower
without one).

> אסור לאדם שיהנה מהעולם הזה בלא ברכה וכל הנהנה מן העולם הזה בלא ברכה כאילו מעל שנאמר לה' הארץ ומלואה ואם תאמר למה לא תקנו ברכה על הריח קודם שיריח

| style | |
|---|---|
| `old` | אסור לאדם שיהנה מהעולם הזה בלא ברכה. וכל הנהנה מן העולם הזה בלא ברכה כאילו מעל שנאמר לה' הארץ ומלואה. ואם תאמר למה לא תקנו ברכה על הריח קודם שיריח |
| `sefer` | אסור לאדם שיהנה מהעולם הזה בלא ברכה. וכל הנהנה מן העולם הזה בלא ברכה כאילו מעל, שנאמר לה' הארץ ומלואה. ואם תאמר למה לא תקנו ברכה על הריח קודם שיריח |
| `modern` | אסור לאדם שיהנה מהעולם הזה בלא ברכה. וכל הנהנה מן העולם הזה בלא ברכה כאילו מעל, שנאמר: "לה' הארץ ומלואה". ואם תאמר: למה לא תקנו ברכה על הריח קודם שיריח? |

**Only marks are added.** The letters, nikud, HTML tags, gershayim and the marks already there are never changed; the
program checks itself and stops if they were.

## Use

Python 3.10 or newer:

```
pip install -r requirements.txt
python punctuate.py in.txt out.txt --style sefer --doubts doubts.txt
```

The model (about 370 MB) is downloaded the first time. A `.txt` file is a passage a line; a `.json` file may be lists
and dictionaries of any depth, every Hebrew string in it a passage (so a file of Sefaria's export works: `--key text`).

`doubts.txt` lists the places the model was not sure of. **Read those, and for print read the whole text once**: it is a
help to an editor, not instead of one. `marks.mend(text, "old words", "new words")` puts one place right in a vowelled
text, written without the nikud.

## Styles

Sefarim are not punctuated alike, so you choose, and a mark the style does not have is never added:

| `--style` | marks |
|---|---|
| `old` | `.` `:` |
| `sefer` | `,` `.` `:` (most sefarim) |
| `sefer?` | the same and `?` |
| `modern` | `,` `.` `:` `;` `?` `!`, quotation marks, dashes |
| `--like text.json` | the marks of a text that is punctuated already, and how many of them |

`--heavy 0` to `1`: how many marks. `--end :`: the mark every passage ends with.

## How good it is

On texts kept out of the training, against their printed punctuation:

| | marks put in the right place | of the sefer's marks, found | the same mark there |
|---|---|---|---|
| Shulchan Aruch, Even HaEzer (other simanim of it were in the training) | 91% | 92% | 91% |
| other sefarim with commas | 86% | 89% | 89% |
| modern punctuation | 87% | 77% | 79% |
| old (`.` and `:`) | 79% | 79% | 99% |

Each of the last three rows is two sefarim only. Part of the difference is taste: two editors do not put every comma
alike.

**Weak:** question marks (three of four put are right, about 60% are found) and quotation marks (about 70% stand exactly
where the print has them, a little over half are found). Pesukim with ta'amim are not for it.

## Teaching it more

```
python prepare.py <a folder of punctuated texts>
python train.py 1.5
python train.py --use
```

`prepare.py` takes only texts whose licence is free, and learns each text's style from the text itself. Needs an NVIDIA
graphics card with 8 GB.

## Credits

- [BEREL 3.0](https://huggingface.co/dicta-il/BEREL_3.0), a language model of rabbinic Hebrew, by **Dicta**: Avi Shmidman,
  Joshua Guedalia, Shaltiel Shmidman, Cheyn Shmuel Shmidman, Eli Handel, Moshe Koppel, "Introducing BEREL: BERT Embeddings for
  Rabbinic-Encoded Language" ([arXiv:2208.01875](https://arxiv.org/abs/2208.01875)). Apache 2.0.
- [Talmud Punctuator D-Q](https://huggingface.co/Joshua2/talmud-punctuator-D-sefaria-quotes) by **Joshua2**: BEREL taught
  the punctuation of the Gemara. MIT. Our model starts from it.
- The sefarim it was then taught on, about 900, in the public domain or under CC0, CC BY or CC BY-SA: listed with their
  editions in [SOURCES.csv](SOURCES.csv). They come from Sefaria, Dicta, Hebrew Wikisource and more, and
  from [our own texts](https://github.com/soferbooks/sofer-texts). The texts themselves are not in this project.
- For question and quotation marks, also articles, memoirs and letters from the public domain collection of
  [Project Ben-Yehuda](https://github.com/projectbenyehuda/public_domain_dump).

What we changed in the model: taught it other kinds of sefarim, a sefer's style, and dashes.

## Licence

GPL-3.0 or later ([LICENSE](LICENSE)): free to use and change, and what is made from it must stay as free. The parts from BEREL under [Apache 2.0](LICENSE-BEREL-Apache-2.0.txt). Made by
[Sofer Books](https://soferbooks.com).
