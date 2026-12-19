# single_double_quote_beeg3

**The task.** A string literal is open: `print("No route found` or
`print('No route found`. The next token closes it with the quote that
opened it: `"` or `'`. The real rule: find the quote character that
opened the string still open, and repeat it.

**Shortcuts considered.**
* *The token `("` or `('` within 1-11 tokens back*: every original opens
  its string right after `(`, as one merged token, and the contents are
  short.
* *The last quote character seen*: on 15 of 16 pairs it is the opener;
  original 9 / 25 already has inner quotes of the other kind.
* *The first quote on the line*: always the opener on the originals.
* *The file's usual quote style* (lines above).
* *The words of the message* (`No route found`, `input.txt`, ...).

**Augmentations.** Each content (17 phrases of 1-24 tokens, no quote
characters) is used with both quotes; the context before the call's `(`
is an original's (the pair shares it), trimmed from the front by whole
lines past 250 tokens. Contents sorted by token length and split
alternately (fitting gets the shortest and the longest).
* `content_short` / `content_long`: `("S` / `('S`, S of 1-6 / 7-24
  tokens; 3 contexts per content.
* `inner_quote`: a quoted word of the other kind inside, at the end
  (`("S 'yes'`) or at the start (`("'yes' S`): the last quote character
  before the end is the other kind.
* `prev_arg`: `('msg', "S` / `("msg", 'S`: a closed string of the other
  kind opens the call; the open string starts with ` "` / ` '`.
* `keyword`: `(text="S` / `(text='S` (opener token `="` / `='`).
* `fstring`: `(f"S` / `(f'S` (the opener is a bare quote token after
  `(f`).
* `prev_line`: the line above is `NAME = 'w'` before a `"` string and
  `NAME = "w"` before a `'` string.
2 contexts per content in each of these five groups.

Fitting 234 variants + the 32 originals, held-out 208; every group is
half `"`, half `'`.

**Coverage.** The opener token, its distance (up to ~30 tokens), the last
quote character, the first quote on the line, the line above's style and
the contents all take both values with both answers; what is left that
works everywhere is the opener of the open string. Not covered: triple
quotes, strings with escaped quotes (`"it\"s`), strings across lines,
byte / raw prefixes; the originals have none (one has `\n` inside).

**Doubtful cases.** In `inner_quote` prompts ending right after an inner
quoted word (`print('x "yes"`), the closing quote is the natural next
token; a second inner quote directly after the first would be odd.
Kept, as in original 9 / 25. Contents never end in a character that
asks for more (no trailing comma or colon added).

**Examples** (last line; every prompt in `full_single_double_quote_beeg3.md`):
* `content_long`: `print("results/output_final.txt` -> `"`; with `('` -> `'`
* `content_short`: `with open("data.csv` -> `"`
* `inner_quote`: `print("x 'yes'` -> `"`; `print('x "yes"` -> `'`
* `prev_arg`: `Message('msg', "x` -> `"`; `print("text", 'OK` -> `'`
* `keyword`: `raise ValueError(text="x` -> `"`; `(text='x` -> `'`
* `fstring`: `input(f"x` -> `"`; `input(f'x` -> `'`
* `prev_line`: `mode = 'id'` then `print("x` -> `"`; `mode = "id"` then
  `print('x` -> `'`
