#%%
import json
import pandas as pd
import json
from sacrebleu.metrics.bleu import BLEU
from sacrebleu.metrics.ter import TER
from sacrebleu.metrics.chrf import CHRF
import numpy as np


def evaluate_metrics(
    translated_texts,
    reference_texts,
):
    bleu = BLEU(effective_order=True)
    chrf = CHRF()

    bleu_sentence_scores = [
        bleu.sentence_score(hyp, [ref]).score
        for hyp, ref in zip(translated_texts, reference_texts)
    ]
    avg_bleu_score = np.mean(bleu_sentence_scores) if bleu_sentence_scores else 0

    chrf_sentence_scores = [
        chrf.sentence_score(hyp, [ref]).score
        for hyp, ref in zip(translated_texts, reference_texts)
    ]
    avg_chrf_score = np.mean(chrf_sentence_scores) if chrf_sentence_scores else 0

    metrics_results = {
        "BLEU": round(float(avg_bleu_score), 4),
        "chrF": round(float(avg_chrf_score), 4)
    }

    return metrics_results


# %%
file_path = './test.json' #yakut translation of Little Prince (google translate)
input_texts = json.load(open(file_path, "r", encoding="utf-8"))

translated_texts, reference_texts = [], []
for data in input_texts:
    translated_texts.append(data["translation"])
    reference_texts.append(data["sah"])

metrics = evaluate_metrics(
    translated_texts,
    reference_texts,
)

print(metrics)

# {'BLEU': 15.8969, 'chrF': 28.7307}

# %%
