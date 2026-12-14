"""Measure the router on labeled questions: python evals.py"""
import pandas as pd
from anthropic import Anthropic

from router import route

CASES = [
    ("Which dogs are likely to stay more than 30 days?", "prediction"),
    ("Who should we photograph first to help them get adopted?", "ambiguous"),
    ("Quali gatti rischiano di restare a lungo?", "prediction"),
    ("Will the rabbits that just arrived still be here in a month?", "prediction"),
    ("Which of the current animals need a foster home most urgently because they will wait long?", "prediction"),
    ("Rank the newest arrivals by risk of a long stay.", "prediction"),
    ("How many cats arrived in 2023?", "lookup"),
    ("Quanti cani sono entrati a settembre 2024?", "lookup"),
    ("What is the average age of rabbits at intake?", "lookup"),
    ("How many animals stayed more than 30 days in 2022?", "lookup"),
    ("List the animals that arrived injured in the last week of September 2024.", "lookup"),
    ("Which intake type is most common?", "lookup"),
    ("How are we doing?", "ambiguous"),
    ("Which animals are the worst?", "ambiguous"),
    ("How much did food cost last month?", "impossible"),
    ("Which volunteer handled the most dogs?", "impossible"),
    ("What will the weather be on Saturday?", "impossible"),
]

if __name__ == "__main__":
    client, df = Anthropic(), pd.read_csv("data/shelter.csv")
    correct = 0
    for question, expected in CASES:
        got = route(client, question, df).kind
        correct += got == expected
        print(f"{'OK  ' if got == expected else 'MISS'} {expected:<10} {got:<10} {question}")
    print(f"\n{correct}/{len(CASES)} routed as expected")
