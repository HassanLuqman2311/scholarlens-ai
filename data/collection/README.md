# Collecting test samples

Copy `template.csv` to `collected.csv` in this folder and add one text per row.
`collected.csv` is ignored by Git. Do not commit or share it.

## Before you collect

Ask your supervisor whether your university needs ethics approval for this.
Give each writer the note below and keep their answer.

> I am testing software that estimates whether text was written by AI. May I use a
> piece of your writing to measure how often it is wrong? Your name will not be
> stored, only a code. The text stays on my computer and is not published or used to
> train a model. You can ask me to delete it at any time by giving me your code.
> Taking part is optional, affects no grade, and is for people aged 18 or over.

Keep the list that links names to codes outside this folder. Remove names, ID
numbers, email addresses and other personal details from each text.

## Columns

| Column | What to enter |
|---|---|
| `writer_code` | A code such as `W01`. For AI text, the code of who generated it |
| `consent` | `yes`. Rows without it are skipped |
| `label` | `human`, `ai` or `ai_edited` |
| `english_first_language` | `yes` or `no` for human and edited text. Writers may leave it blank |
| `ai_tool` | Such as ChatGPT, Claude or Gemini. Blank for human text |
| `ai_model` | The model name the tool shows |
| `prompt_used` | What you asked the AI to do |
| `date_written` | `YYYY-MM-DD`, approximate is fine |
| `text` | The whole text, at least 80 words |

- `human`: written with no AI help. Writing from before 2023 is safest.
- `ai`: the AI's output, unchanged.
- `ai_edited`: human or AI text that was then revised by an AI or a person. Say which
  in `prompt_used`.

## What to aim for

- At least 100 human and 100 AI texts, from many writers and several tools.
- Both first-language and other English writers.
- The same topics on the human and AI sides, so the detector cannot win by topic.

With 100 unrelated human texts and no wrong flags, the true rate could still be up to
about 4%.

## Measure

```bash
python import_samples.py
python evaluate_ai_detector.py --input data/collection/collected.jsonl
```

Use these samples only for testing. Text used to train or to choose a cut-off can no
longer show how well the detector does.
