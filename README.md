# Recommender Systems

Two Python homework assignments that go from fitting a line to recommending items. I wrote them for CSE 258, Recommender Systems and Web Mining, at UC San Diego in fall 2023.

| **Guess what rating a user will give** | **How similar are two items?** |
|:---:|:---:|
| <img src="images/guide/rating-prediction.gif" width="390" alt="Animation: start with the average rating of an item, then adjust it by how the user rated similar items"> | <img src="images/guide/jaccard-similarity.gif" width="390" alt="Animation: divide the buyers of both items by the buyers of either item"> |

The [visual guide](#visual-guide) below explains the ideas step by step.

## Three steps

A recommender uses past data to guess what a person will like. The homework gets there in three steps:

| Step | Question | Method | Data | Where |
|---|---|---|---|---|
| 1. Predict a number | How many stars does this review give? | Linear regression | 10,000 book reviews | [HW1](HW1/homework1.py), Q1–Q4 |
| 2. Predict yes or no | Is this a good review? Is this beer strong? | Logistic regression | 50,000 beer reviews | [HW1](HW1/homework1.py), Q5–Q7 and [HW2](HW2/homework2.py), Q1–Q4 |
| 3. Predict for one person | What will this user give this item? | Collaborative filtering | Amazon reviews of musical instruments | [HW2](HW2/homework2.py), Q5–Q7 |

Steps 1 and 2 look at what is in a review. Step 3 ignores the item itself and only looks at who bought it and how they rated it.

## Visual guide

I made these animations while relearning the course. Feel free to use them in your own notes or slides. If you do, a link to this repo would be lovely. 😊

Numbers marked as real come from my 2023 answers. The rest are small invented examples.

### 1. Predict a number

**How does a model learn from data?** It gives each piece of information a weight and adds them up. Training finds the weights with the smallest error.

**Why not feed it any number?** Writing weekdays as 0 to 6 forces the prediction to rise or fall by the same amount every day. Giving each day its own column avoids that.

| **Linear regression** | **One-hot encoding** |
|:---:|:---:|
| <img src="images/guide/linear-regression.gif" width="390" alt="Animation: the line with the smallest mean squared error through ratings and review lengths"> | <img src="images/guide/one-hot-encoding.gif" width="390" alt="Animation: a weekday as one number gives a straight line, and one column per day gives each day its own level"> |

### 2. Predict yes or no

**What changes when the answer is yes or no?** The model still adds up weights, then squeezes the result into a probability between 0 and 1.

**How do you know that it is any good?** Accuracy can mislead. If 67% of the reviews are good, always saying “good” is right 67% of the time. The balanced error rate checks each class separately. Precision@k looks only at the top of the list, which is what people see in a recommender.

| **Logistic regression** | **Balanced error rate** |
|:---:|:---:|
| <img src="images/guide/logistic-regression.gif" width="390" alt="Animation: a straight line becomes an S curve, is cut at 0.5, and the two classes are balanced"> | <img src="images/guide/balanced-error-rate.gif" width="390" alt="Animation: a model that always says good has 67% accuracy but a balanced error rate of 50%"> |
| **Precision@k** | **Training, validation and test sets** |
| <img src="images/guide/precision-at-k.gif" width="390" alt="Animation: sort reviews by score and count the good ones among the first k"> | <img src="images/guide/train-validation-test.gif" width="390" alt="Animation: train five models, choose one on the validation set, and check it once on the test set"> |

**Which information matters?** Leave one kind out, train again, and see how much worse it gets.

<img src="images/guide/ablation.gif" width="390" alt="Animation: without the beer style, wrong answers go from 13.6% to 31.6%">

### 3. Predict for one person

**What if we know nothing about the item?** People who bought the same things may have similar taste. The similarity of two items is the number of shared buyers divided by all their buyers. A user's rating for a new item is then its average, shifted by how that user rated similar items. Both ideas are animated [at the top](#recommender-systems).

**Should old ratings count as much as new ones?** Tastes change, so I tried to give recent ratings more weight. A bug meant that it never worked, which I only noticed three years later.

<img src="images/guide/time-decay.gif" width="390" alt="Animation: how time decay works, and why the original code gave every rating a weight of 0">

**What I take from it:** the plain average (1.699) beat the similar items (1.717). Most people review very few items, so two items rarely share buyers. The most similar item in question 5 scored only 0.015 out of 1.

## Results

These are the numbers I handed in, from [HW1](HW1/answers_hw1.txt) and [HW2](HW2/answers_hw2.txt). **I corrected the scripts in 2026 and have not run them on the full data again**, so the last column says which numbers to read with care.

| Question | Result in 2023 | Note |
|---|---|---|
| HW1 Q4: rating from length and date | MSE 1.626 with one-hot dates, 1.628 with plain numbers | |
| HW1 Q5: good review, from length only | BER 0.468 | |
| HW1 Q7: good review, from more features | BER 0.175 | Measured on the training data, not on a test set |
| HW2 Q3: strong beer, best model | 13.6% wrong on the test set | Reported as BER, but it is the plain error rate. The same goes for Q1, Q2 and Q4 |
| HW2 Q6: rating from similar items | MSE 1.717 | |
| HW2 Q7: the same with time decay | MSE 1.699 | The decay had no effect. This is the result of the plain average |

What I changed in the scripts:

- **Time decay:** the date of the review to predict is now passed in. Before, it counted as 1970, so every weight was 0. A rating now loses half its weight every year. I have not tuned that value.
- **Balanced error rate:** HW2 now computes it as defined.
- **Test set:** HW1 Q7 now holds back half of the reviews and measures on those. The beer style is one-hot encoded.
- **Reading the data:** `ast.literal_eval` replaces `eval`, which would run any code in the file.

The [notebook in HW1](HW1/Homework%201%20stub.ipynb) is my original version, without these corrections.

## Run it

You need Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

The data is not in this repo. Put the files in the folder of the homework that uses them:

| File | Size | Used by |
|---|---|---|
| [fantasy_10000.json.gz](https://cseweb.ucsd.edu/classes/fa23/cse258-a/data/fantasy_10000.json.gz) | 4 MB | HW1 |
| [beer_50000.json](https://cseweb.ucsd.edu/classes/fa23/cse258-a/data/beer_50000.json) | 61 MB | HW1 and HW2 |
| [amazon_reviews_us_Musical_Instruments_v1_00.tsv.gz](https://mcauleylab.ucsd.edu/public_datasets/pml_data/amazon_reviews_us_Musical_Instruments_v1_00.tsv.gz) | 193 MB | HW2 |

```bash
cd HW1 && python homework1.py
```

```bash
cd HW2 && python homework2.py
```

## Credits

The questions and the data come from [CSE 258](https://cseweb.ucsd.edu/classes/fa23/cse258-a/). More datasets like these are on the [course's dataset page](https://cseweb.ucsd.edu/~jmcauley/datasets.html). If you are taking the course now, please write your own solutions first.
