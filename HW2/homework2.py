"""Homework 2: tune a classifier, find similar items, and predict ratings.

Needs beer_50000.json and amazon_reviews_us_Musical_Instruments_v1_00.tsv.gz
in the current folder.
"""
import ast
import gzip
import random
from collections import defaultdict
from datetime import date

HALF_LIFE_DAYS = 365  # after this time, a rating counts half as much; not tuned


# ---------- Part 1: is this a strong beer? ----------


def load_beers(path="beer_50000.json"):
    # Each line is a Python dict, not JSON. literal_eval reads it without running it as code.
    with open(path, encoding="utf8") as f:
        return [ast.literal_eval(line) for line in f]


def ber(y, predictions):
    """Balanced error rate: the average of the error rates of the two classes."""
    wrong = {True: 0, False: 0}
    total = {True: 0, False: 0}
    for truth, prediction in zip(y, predictions):
        total[bool(truth)] += 1
        wrong[bool(truth)] += bool(truth) != bool(prediction)
    return 0.5 * (wrong[True] / total[True] + wrong[False] / total[False])


class BeerExperiment:
    def __init__(self, beers):
        random.seed(0)
        random.shuffle(beers)
        half, three_quarters = len(beers) // 2, len(beers) * 3 // 4
        self.train = beers[:half]
        self.valid = beers[half:three_quarters]
        self.test = beers[three_quarters:]
        self.max_length = max(len(d["review/text"]) for d in beers)

        counts = defaultdict(int)
        for d in beers:
            counts[d["beer/style"]] += 1
        self.style_column = {s: i for i, s in enumerate(s for s in counts if counts[s] > 1000)}

    def features(self, d, style, ratings, length):
        row = []
        if style:  # one column per common style
            row = [0] * len(self.style_column)
            if d["beer/style"] in self.style_column:
                row[self.style_column[d["beer/style"]]] = 1
        if ratings:
            row += [d["review/" + r] for r in ("aroma", "overall", "appearance", "palate", "taste")]
        if length:
            row.append(len(d["review/text"]) / self.max_length)
        return row

    def run(self, C, style=True, ratings=True, length=True):
        """Train on the training set. Return the BER on the validation and test sets."""
        from sklearn.linear_model import LogisticRegression

        def matrix(data):
            return [self.features(d, style, ratings, length) for d in data]

        def labels(data):
            return [d["beer/ABV"] > 7 for d in data]

        model = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
        model.fit(matrix(self.train), labels(self.train))
        return [ber(labels(data), model.predict(matrix(data))) for data in (self.valid, self.test)]


def beer_questions(beers):
    answers = {}
    experiment = BeerExperiment(beers)

    # Q1: only the style. Q2: all features
    answers["Q1"] = experiment.run(10, ratings=False, length=False)
    answers["Q2"] = experiment.run(10)

    # Q3: choose C on the validation set, then look at the test set
    results = {C: experiment.run(C) for C in (0.001, 0.01, 0.1, 1, 10)}
    best = min(results, key=lambda C: results[C][0])
    answers["Q3"] = [best] + results[best]

    # Q4: leave out one group of features at a time
    answers["Q4"] = [experiment.run(1, **{group: False})[1] for group in ("style", "ratings", "length")]
    return answers


# ---------- Part 2: which items are similar, and what rating will a user give? ----------


def load_reviews(path="amazon_reviews_us_Musical_Instruments_v1_00.tsv.gz"):
    """Return (user, item, stars, date), with only the first review of each user for an item."""
    reviews, seen = [], set()
    with gzip.open(path, "rt", encoding="utf8") as f:
        header = f.readline().strip().split("\t")
        for line in f:
            d = dict(zip(header, line.strip().split("\t")))
            pair = d["customer_id"], d["product_id"]
            if pair not in seen:
                seen.add(pair)
                reviews.append((*pair, int(d["star_rating"]), date.fromisoformat(d["review_date"])))
    return reviews


def jaccard(a, b):
    """Shared members divided by all members."""
    union = len(a | b)
    return len(a & b) / union if union else 0


class ItemRecommender:
    def __init__(self, reviews):
        self.users_of = defaultdict(set)
        self.reviews_of = defaultdict(list)  # user -> [(item, stars, date)]
        stars_of = defaultdict(list)
        for user, item, stars, day in reviews:
            self.users_of[item].add(user)
            self.reviews_of[user].append((item, stars, day))
            stars_of[item].append(stars)
        self.item_average = {i: sum(s) / len(s) for i, s in stars_of.items()}
        self.overall_average = sum(r[2] for r in reviews) / len(reviews)

    def most_similar(self, item, n=10):
        users = self.users_of[item]
        similar = [(jaccard(users, others), i) for i, others in self.users_of.items() if i != item]
        return sorted(similar, reverse=True)[:n]

    def predict(self, user, item, day=None):
        """The average of the item, shifted by how the user rated similar items.

        With a day, ratings from around that day count more than ratings far from it.
        """
        average = self.item_average.get(item, self.overall_average)
        users = self.users_of.get(item, set())
        shift = weights = 0
        for other, stars, other_day in self.reviews_of.get(user, []):
            if other == item:
                continue
            weight = jaccard(users, self.users_of[other])
            if day is not None:
                weight *= 0.5 ** (abs((day - other_day).days) / HALF_LIFE_DAYS)
            shift += weight * (stars - self.item_average[other])
            weights += weight
        return average + shift / weights if weights > 0 else average


def mse(y, predictions):
    return sum((a - b) ** 2 for a, b in zip(y, predictions)) / len(y)


def item_questions(reviews):
    answers = {}
    cut = int(len(reviews) * 0.9)
    train, test = reviews[:cut], reviews[cut:]
    model = ItemRecommender(train)
    stars = [r[2] for r in test]

    # Q5: the items most similar to this one
    answers["Q5"] = model.most_similar("B00KCHRKD6")

    # Q6: predict the ratings in the test set
    answers["Q6"] = mse(stars, [model.predict(user, item) for user, item, _, _ in test])

    # Q7: the same, with ratings from around the same time counting more
    answers["Q7"] = mse(stars, [model.predict(user, item, day) for user, item, _, day in test])
    return answers


if __name__ == "__main__":
    answers = {**beer_questions(load_beers()), **item_questions(load_reviews())}
    for question, answer in answers.items():
        print(question, answer)
