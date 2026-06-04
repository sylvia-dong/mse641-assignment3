#!/usr/bin/env python3
"""
MSE 641 Assignment 3: Word2Vec Training with Gensim
-----------------------------------------
Author: Sylvia Dong
Student ID: 21227481
"""

import os
import json
from gensim.models import Word2Vec


def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [line.strip().split(',') for line in f if line.strip()]
    return data


def train_word2vec_model(sentences, vector_size=100, window=5,
                         min_count=5, workers=4, epochs=10, sg=1):

    model = Word2Vec(
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg
    )

    model.build_vocab(sentences)

    model.train(
        sentences,
        total_examples=model.corpus_count,
        epochs=epochs
    )

    return model


def find_similar_words(model, word, topn=20):

    if word in model.wv:
        return model.wv.most_similar(word, topn=topn)
    else:
        print(f"Word '{word}' not found in vocabulary.")
        return []


def save_model(model, filepath):

    model.save(filepath)


def load_model(filepath):

    return Word2Vec.load(filepath)


def analyze_word_similarities(model):

    results = {
        'good_similar': [],
        'bad_similar': [],
        'analysis': {
            'good_words': [],
            'bad_words': []
        }
    }

    good_similar = find_similar_words(model, 'good', topn=20)
    bad_similar = find_similar_words(model, 'bad', topn=20)

    results['good_similar'] = [
        [word, float(score)] for word, score in good_similar
    ]

    results['bad_similar'] = [
        [word, float(score)] for word, score in bad_similar
    ]

    results['analysis']['good_words'] = [
        word for word, score in good_similar
    ]

    results['analysis']['bad_words'] = [
        word for word, score in bad_similar
    ]

    return results


def save_results(results, filepath='word_similarities.json'):

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main():

    print("Starting Word2Vec training...")

    data_path = 'data/train_small.csv'

    if not os.path.exists(data_path):
        data_path = 'data/train.csv'

    if not os.path.exists(data_path):
        data_path = 'data/train_ns.csv'

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            "No training data found in data/ directory."
        )

    print(f"Loading data from {data_path}...")

    sentences = load_data(data_path)

    print(f"Loaded {len(sentences)} sentences.")

    model = train_word2vec_model(
        sentences,
        vector_size=100,
        window=5,
        min_count=5,
        workers=4,
        epochs=10,
        sg=1
    )

    save_model(model, 'word2vec_model.model')

    print("Model saved as word2vec_model.model")

    results = analyze_word_similarities(model)

    save_results(results, 'word_similarities.json')

    print("Results saved as word_similarities.json")

    print("\nTop words similar to good:")

    for word, score in results['good_similar'][:10]:
        print(word, score)

    print("\nTop words similar to bad:")

    for word, score in results['bad_similar'][:10]:
        print(word, score)


if __name__ == "__main__":
    main()