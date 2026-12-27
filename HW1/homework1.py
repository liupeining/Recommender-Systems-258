"""Homework 1: predict ratings with linear regression, and classify reviews.

Needs fantasy_10000.json.gz and beer_50000.json in the current folder.
"""
import ast
import gzip
import json
import random

import dateutil.parser
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import confusion_matrix, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_books(path="fantasy_10000.json.gz"):
    with gzip.open(path, "rt", encoding="utf8") as f:
        books = [json.loads(line) for line in f]
    for d in books:
        d["parsed_date"] = dateutil.parser.parse(d["date_added"])
    return books


def load_beers(path="beer_50000.json"):
    # Each line is a Python dict, not JSON. literal_eval reads it without running it as code.
    with open(path, encoding="utf8") as f:
        return [ast.literal_eval(line) for line in f]


def one_hot(index, size):
    """The first value becomes all zeros, so that no column repeats another."""
    row = [0] * (size - 1)
    if index > 0:
        row[index - 1] = 1
    return row


def date_as_one_hot(d, max_length):
    t = d["parsed_date"]
    return [1, len(d["review_text"]) / max_length] + one_hot(t.weekday(), 7) + one_hot(t.month - 1, 12)


def date_as_numbers(d, max_length):
    t = d["parsed_date"]
    return [1, len(d["review_text"]) / max_length, t.weekday(), t.month]


def ber(y, predictions):
    """Balanced error rate: the average of the error rates of the two classes."""
    tn, fp, fn, tp = confusion_matrix(y, predictions).ravel()
    return 0.5 * (fp / (tn + fp) + fn / (tp + fn))


def precision_at_k(y, scores, k):
    """Of the k reviews with the highest scores, how many are really positive?"""
    best_first = np.argsort(scores)[::-1]
    return float(np.mean(np.array(y)[best_first[:k]]))


def beer_features(d):
    # DictVectorizer turns the style, a string, into one column per style.
    return {
        "length": len(d["review/text"]),
        "style": d.get("beer/style", ""),
        "abv": d.get("beer/ABV", 0),
        "appearance": d.get("review/appearance", 0),
        "palate": d.get("review/palate", 0),
        "taste": d.get("review/taste", 0),
        "aroma": d.get("review/aroma", 0),
        "name_length": len(d.get("user/profileName", "")),
    }


def rating_questions(books):
    answers = {}
    max_length = max(len(d["review_text"]) for d in books)
    y = [d["rating"] for d in books]

    # Q1: rating from the length of the review
    X = [[len(d["review_text"]) / max_length] for d in books]
    model = LinearRegression().fit(X, y)
    answers["Q1"] = [model.intercept_, model.coef_[0], mean_squared_error(y, model.predict(X))]

    # Q2: add the date as one-hot columns
    answers["Q2"] = [date_as_one_hot(d, max_length) for d in books[:2]]

    # Q3: one-hot columns against plain numbers
    answers["Q3"] = []
    for features in (date_as_one_hot, date_as_numbers):
        X = [features(d, max_length) for d in books]
        model = LinearRegression().fit(X, y)
        answers["Q3"].append(mean_squared_error(y, model.predict(X)))

    # Q4: the same comparison on reviews that the model has not seen
    random.seed(0)
    random.shuffle(books)
    y = [d["rating"] for d in books]
    half = len(books) // 2
    answers["Q4"] = []
    for features in (date_as_one_hot, date_as_numbers):
        X = [features(d, max_length) for d in books]
        model = LinearRegression().fit(X[:half], y[:half])
        answers["Q4"].append(mean_squared_error(y[half:], model.predict(X[half:])))
    return answers


def review_questions(beers):
    answers = {}
    y = [1 if d["review/overall"] >= 4 else 0 for d in beers]

    # Q5: is it a good review? Judge by the length only
    X = [[len(d["review/text"])] for d in beers]
    model = LogisticRegression(class_weight="balanced").fit(X, y)
    predictions = model.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, predictions).ravel()
    answers["Q5"] = [int(tp), int(tn), int(fp), int(fn), ber(y, predictions)]

    # Q6: how good are the most confident predictions?
    scores = model.predict_proba(X)[:, 1]
    answers["Q6"] = [precision_at_k(y, scores, k) for k in (1, 100, 1000, 10000)]

    # Q7: more features, measured on reviews that the model has not seen
    order = list(range(len(beers)))
    random.seed(0)
    random.shuffle(order)
    train, test = order[: len(order) // 2], order[len(order) // 2 :]
    X = [beer_features(d) for d in beers]
    model = make_pipeline(
        DictVectorizer(),
        StandardScaler(with_mean=False),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    )
    model.fit([X[i] for i in train], [y[i] for i in train])
    predictions = model.predict([X[i] for i in test])
    answers["Q7"] = [
        "Adds the beer style, alcohol, the four other ratings, and the length of the user name.",
        ber([y[i] for i in test], predictions),
    ]
    return answers


if __name__ == "__main__":
    answers = {**rating_questions(load_books()), **review_questions(load_beers())}
    for question, answer in answers.items():
        print(question, answer)
