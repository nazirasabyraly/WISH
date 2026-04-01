Overview
Punctuation carries meaning. It marks where sentences end, where pauses belong, and whether something is a statement or a question. Without it, text becomes a flat, unbroken stream of words — hard to read and difficult for NLP systems to process.

Punctuation restoration is the task of taking plain, unpunctuated text and predicting where punctuation marks belong. The primary application is Automatic Speech Recognition (ASR): ASR systems transcribe speech into raw lowercase text with no punctuation, and that output must be restored before it can be displayed to users or used in downstream tasks like summarization, translation, or dialogue systems.

Your task: given a sequence of lowercase, punctuation-stripped Kazakh words, predict a punctuation label for each word — specifically, what punctuation (if any) should follow it.

Input:  сәлем менің атым бақыт қалың қалай
Output: COMMA     O     O   PERIOD O    QUESTION
→ "Сәлем, менің атым Бахыт. Қалың қалай?"
Note: your task is to predict punctuation labels only. Capitalization in the rendered example above is shown purely for readability — you do not need to predict or output it.

Start

a day ago
Close
a day to go
Description
Task Description
This is a token classification problem. For each whitespace-split word in input_text, predict one of:

Label	Meaning	Example
O	No punctuation after this word	most words
COMMA	Comma follows	сәлем → сәлем,
PERIOD	Period follows (sentence end)	Бахыт → Бахыт.
QUESTION	Question mark follows	қалай → қалай?
Note: exclamation marks are mapped to PERIOD (sentence boundary).

Evaluation
Submissions are scored using Macro F1 over {COMMA, PERIOD, QUESTION}.

F1 is the harmonic mean of precision and recall for a single class:

Precision — of all the times your model predicted this label, how often was it right?
Recall — of all the times this label actually appeared, how often did your model find it?

Macro F1 computes F1 separately for each class and then takes the simple average — so every class matters equally regardless of frequency:


O is excluded from scoring — it is the dominant class (~85% of tokens) and trivially easy to predict. A model that outputs all-O scores 0.000.

The final score is the unweighted average of the F1 scores for each of the three punctuation classes:

Class	What it rewards
COMMA	Correctly placed commas (hardest — often ambiguous)
PERIOD	Correctly placed sentence boundaries
QUESTION	Correctly identified questions
Each class contributes equally to the final score regardless of how often it appears in the data.

Higher is better. The score ranges from 0.0 to 1.0 — a perfect model scores 1.0, and a model that predicts all-O scores 0.0.

from sklearn.metrics import f1_score
score = f1_score(y_true, y_pred,
                 labels=['COMMA', 'PERIOD', 'QUESTION'],
                 average='macro')
Citation
BakhytMo. KazPunct-Hackathon. https://kaggle.com/competitions/kaz-punct-hackathon, 2026. Kaggle.


Dataset Description
Data Files
File	Rows	Description
train_example.csv	500	Fully labeled examples showing the exact input/output format. Not a complete training set — use it to understand the format and sanity-check your pipeline.
test.csv	3,552	Paragraphs without labels — your model must predict the labels for these.
sample_submission.csv	3,552	A valid submission template. All labels default to O (scores 0.000).
Column Schema
Column	Present in	Description
id	All files	Unique row identifier (format: kzp_XXXXX)
input_text	All files	Lowercase, punctuation-stripped Kazakh text. Whitespace-split gives the token sequence.
labels	train_example only	Space-separated label sequence, one label per whitespace-split token in input_text.
What does a row look like?
Each input_text row contains 2–3 concatenated sentences that have been lowercased and stripped of all punctuation. The labels column contains exactly as many space-separated tokens as there are whitespace-split words in input_text.

Example:

id:          kzp_00008
input_text:  жаңа кеңсеге көшу мерзімі белгіленді ме логистиканы жоспарлау маңызды
labels:      O O O O O QUESTION O O PERIOD
Rendered: "Жаңа кеңсеге көшу мерзімі белгіленді ме? Логистиканы жоспарлау маңызды."

Token count and length
Tokens are defined by whitespace splitting only (Python: input_text.split()).
Rows range from approximately 10 to 60 tokens.
The number of labels in your submission must exactly match the number of whitespace-split tokens in input_text. See the Submission Format section for how mismatches are handled.
Test set
The test set consists of naturally occurring Kazakh text drawn from multiple domains and registers (news, conversational, formal, web). The specific source documents are not disclosed to prevent targeted data leakage. Domain distribution in the test set is intentionally broad — a model that only trains on one domain (e.g., only news) may underperform on conversational or informal text.

Building Your Training Set
train_example.csv contains only 500 rows — this is intentionally not a full training set. It exists to show you the exact data format. To build a competitive model, you must construct your own training corpus.

How to create labeled training data
The process is straightforward:

Find any Kazakh text that already contains punctuation (books, news articles, Wikipedia, subtitles, etc.)
Strip punctuation to create input_text
Record the original punctuation positions as token labels
import re

def strip_and_label(text):
    tokens = text.split()
    labels = []
    clean_tokens = []
    for token in tokens:
        if token.endswith('?'):
            labels.append('QUESTION')
            clean_tokens.append(token[:-1].lower())
        elif token.endswith(('.', '!')):
            labels.append('PERIOD')
            clean_tokens.append(token[:-1].lower())
        elif token.endswith(','):
            labels.append('COMMA')
            clean_tokens.append(token[:-1].lower())
        else:
            labels.append('O')
            clean_tokens.append(token.lower())
    return ' '.join(clean_tokens), ' '.join(labels)
This is a minimal sketch. Real text requires more careful preprocessing (handling quotes, multi-character tokens, Kazakh-specific punctuation, etc.).

Recommended starting datasets
The primary recommended source is kz-transformers/multidomain-kazakh-dataset on Hugging Face — one of the largest open Kazakh corpora, covering Wikipedia, news, books, and web text.

You are not limited to this source. Any Kazakh text corpus you find is permitted. See the Rules section for details.

Domain coverage matters
Because the test set covers multiple domains, we strongly recommend building a training corpus that is similarly diverse. A model trained only on news text will likely struggle on conversational text. Aim for at least Wikipedia + news + web/informal if possible.

Submission Format
One row per test example. The labels column contains space-separated predictions, one label per whitespace-split token in input_text.

id,labels
kzp_00001,O O O PERIOD O O QUESTION O PERIOD
kzp_00002,O COMMA O O O PERIOD
Length matching
The number of labels must exactly match the number of whitespace-split tokens in input_text for each row. If they do not match:

Too few labels: the submission is padded with O on the right.
Too many labels: the extra labels are trimmed from the right.
Both cases will silently hurt your score. We strongly recommend validating label counts before submitting:

import pandas as pd

test = pd.read_csv('test.csv')
sub = pd.read_csv('my_submission.csv')

for _, row in test.iterrows():
    expected = len(row['input_text'].split())
    actual = len(sub.loc[sub['id'] == row['id'], 'labels'].values[0].split())
    assert expected == actual, f"Length mismatch on {row['id']}: expected {expected}, got {actual}"
Valid label values
Each label must be one of exactly: O, COMMA, PERIOD, QUESTION. Any other value will cause a scoring error.

Files
3 files

Size
1.5 MB

Type
csv

License
Attribution 4.0 International (CC BY 4.0)

sample_submission.csv(208.82 kB)

2 of 2 columns


id

labels
3552

unique values
O O O O O O O O O O O O O O O O O O O O O O
4%
O O O O O O O O O O O O O O O O O O O O O O O O O O
4%
Other (3263)
92%
kzp_00001
O O O O O O O O O O
kzp_00002
O O O O O O O O O O O O O O O
kzp_00003
O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00004
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00005
O O O O O O O O O O O O O O O O O O
kzp_00006
O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00007
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00008
O O O O O O O O O
kzp_00009
O O O O O O O O O O O O O O O O O O O O O O O
kzp_00010
O O O O O O O O O O O O O O
kzp_00011
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00012
O O O O O O O O O O O
kzp_00013
O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00014
O O O O O O O O O O O O O O O O O O O O O
kzp_00015
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00016
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00017
O O O O O O O O O O O O O O O O O
kzp_00018
O O O O O O O O O O O O O O O O
kzp_00019
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00020
O O O O O O O O O O O O O
kzp_00021
O O O O O O O O
kzp_00022
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00023
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00024
O O O O O O O O O O O
kzp_00025
O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00026
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00027
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00028
O O O O O O O O O O O O O O O O O O O O
kzp_00029
O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00030
O O O O O O O O O O O O O O O O O O
kzp_00031
O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00032
O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00033
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00034
O O O O O O O O O O O O O O O O O O
kzp_00035
O O O O O O O O O O O O O O O O O O O O O
kzp_00036
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00037
O O O O O O O O O O O O O O O O O O O O O O
kzp_00038
O O O O O O O O O O O O O O O O O O O
kzp_00039
O O O O O O O O O O O O O O O O O O O O O O O
kzp_00040
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00041
O O O O O O O O O O O
kzp_00042
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00043
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00044
O O O O O O O O O O O O O O O O O O O O
kzp_00045
O O O O O O O O O O O O O O O O O O
kzp_00046
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00047
O O O O O O O O O O O O O O O O O O
kzp_00048
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00049
O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O O
kzp_00050
O O O O O O O O O O O O O O O O O O O O O O O O O O O O
Data Explorer
1.5 MB

sample_submission.csv

test.csv

train_example.csv

Summary
3 files

7 columns


Download All
kaggle competitions download -c kaz-punct-hackathon
Download using Kaggle CLI

kagglehub.competition_download('kaz-punct-hackathon')
Download using kagglehub

Metadata
License
Attribution 4.0 International (CC BY 4.0)