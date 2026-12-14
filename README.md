<<<<<<< HEAD
# Shelter Agent: who will still be waiting next month?

An LLM agent for Advent of TabPFN-4, door 10. Ask a question about a table; it decides
whether the answer is **already in the data** or has to be **predicted** with TabPFN.

The demo uses 8 years of real records from Long Beach Animal Care Services. It is
1 October 2024: which animals should get extra help (photos, foster, adoption events)
before they spend more than 30 days in a kennel?

```
question + CSV -> router (Claude) -+-> lookup      -> pandas
                                   +-> prediction  -> checks -> backtest -> TabPFN-4
                                   +-> ambiguous   -> asks one question
                                   +-> impossible  -> says what is missing
```

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...   # console.anthropic.com
export TABPFN_TOKEN=...        # platform.priorlabs.ai -> API Keys
python prepare_data.py
python agent.py data/shelter.csv "Which dogs are likely to wait more than 30 days?"
python agent.py data/shelter.csv "Quanti gatti sono entrati a settembre 2024?"
python agent.py data/shelter.csv "Which animals are the worst?"
```

## Web interface

```bash
export APP_PASSWORD=choose-one   # required if the server is public
uvicorn api:app --reload --port 8080   # then open http://localhost:8080
```

## Deploy (Google Cloud Run)

Put `ANTHROPIC_API_KEY`, `TABPFN_TOKEN` and `APP_PASSWORD` in Secret Manager, give the
service account access to them, then:

```bash
gcloud run deploy shelter-agent --source . --region europe-west1 \
  --allow-unauthenticated --timeout 600 --memory 1Gi --max-instances 1 \
  --set-secrets ANTHROPIC_API_KEY=ANTHROPIC_API_KEY:latest,TABPFN_TOKEN=TABPFN_TOKEN:latest,APP_PASSWORD=APP_PASSWORD:latest
```

## Why you can trust it (up to a point)

- **The LLM plans, code computes.** No LLM-written code is executed.
- **No peeking at the future.** Outcome columns are removed; a label exists only when 30
  days have passed; `sex` is reduced to male/female because neutering status can change
  after intake.
- **Tested before it speaks.** The newest 20% of labeled rows are hidden and compared
  with a naive baseline. If the model does not beat it, the answer says so.
- **It refuses** when there is nothing to predict or too little data.

## Check it

```bash
pytest          # offline, no keys needed
python evals.py # router accuracy on 17 labeled questions (LLM key)
python score.py # predictions against what really happened (TabPFN token)
```

## Limits

- One table at a time; rows to predict are those with an empty target.
- Data is sent to the Anthropic API (column summaries, top results) and to the Prior Labs
  API (the table used for prediction). Do not use it with sensitive data as is.
- A high risk score is a reason to give an animal more help, never less.
- Influential columns are associations, not causes. One city, one shelter.

Data: City of Long Beach, via [TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/main/data/2025/2025-03-04).

## Video script (90 seconds)

1. The problem: 135 animals waiting, limited foster homes. Who gets help first?
2. A lookup question: instant, no model.
3. The prediction question: show the backtest, the ranking and the drivers.
4. The vague question: the agent asks instead of guessing.
5. Run `score.py`: what really happened to those animals.
=======
# shelter_agent
>>>>>>> 4511f27ede4b680f3be7704ce43f173beb499cb7
