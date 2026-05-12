import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

import json
import time
import pandas as pd

from rouge import Rouge

from nltk.translate.bleu_score import sentence_bleu

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.metrics.pairwise import cosine_similarity

from rag_pipeline import (
    load_rag_pipeline,
    ask_question
)

print("\nLoading Financial RAG Pipeline...\n")

chain = load_rag_pipeline()

rouge = Rouge()

with open("evaluation/test_questions.json", "r") as f:
    test_data = json.load(f)

results = []

print("\n========== RUNNING EVALUATION ==========\n")

def calculate_relevance_score(answer, ground_truth):

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(
        [answer, ground_truth]
    )

    similarity = cosine_similarity(
        vectors[0:1],
        vectors[1:2]
    )[0][0]

    return similarity

for idx, item in enumerate(test_data):

    question = item["question"]

    ground_truth = item["ground_truth"]

    print(f"\nEvaluating Question {idx+1}")

    start_time = time.time()

    response = ask_question(
        chain,
        question
    )

    latency = time.time() - start_time

    generated_answer = response["answer"]

    # ROUGE Scores
    rouge_scores = rouge.get_scores(
        generated_answer,
        ground_truth
    )[0]

    rouge1 = round(
        rouge_scores["rouge-1"]["f"],
        4
    )

    rouge2 = round(
        rouge_scores["rouge-2"]["f"],
        4
    )

    rougel = round(
        rouge_scores["rouge-l"]["f"],
        4
    )

    # BLEU Score
    bleu = sentence_bleu(
        [ground_truth.split()],
        generated_answer.split()
    )

    bleu = round(bleu, 4)

    # Relevance Score
    relevance = calculate_relevance_score(
        generated_answer,
        ground_truth
    )

    relevance = round(relevance, 4)

    result = {

        "question": question,

        "generated_answer": generated_answer,

        "ground_truth": ground_truth,

        "latency_seconds": round(latency, 2),

        "rouge1_f1": rouge1,

        "rouge2_f1": rouge2,

        "rougeL_f1": rougel,

        "bleu_score": bleu,

        "relevance_score": relevance
    }

    results.append(result)

    print(f"Latency: {latency:.2f} sec")

    print(f"ROUGE-1: {rouge1}")

    print(f"ROUGE-2: {rouge2}")

    print(f"ROUGE-L: {rougel}")

    print(f"BLEU Score: {bleu}")

    print(f"Relevance Score: {relevance}")

df = pd.DataFrame(results)

df.to_csv(
    "evaluation/evaluation_results.csv",
    index=False
)

print("\n========== FINAL RESULTS ==========\n")

print(df)

print(
    "\nEvaluation results saved to:\n"
    "evaluation/evaluation_results.csv\n"
)
