# Search Engine for Mama Chidi Kitchen (Enugu, Nigeria)

Business: **Mama Chidi Kitchen**, a Nigerian food vendor in Enugu that sells jollof rice, swallow, soups and grilled chicken, delivers within Enugu, and caters for parties.

Files in this solution:

- `data.py` - 10 FAQs, 8 background sentences, test questions
- `search_engine.py` - Word2Vec training, sentence vectors, ChromaDB storage, semantic search, keyword search, distance-limit fallback
- `run_output.txt` - full console output of the final run
- `results.json` - machine-readable search results
- `chroma_db/` - persistent ChromaDB collection created by the run

Reproduce with:

```bash
py -3.11 -u search_engine.py
```

---

## Task 1: Create Your Data

All text below is lowercase and contains no punctuation.

### 10 FAQs

| id | category | text |
|---|---|---|
| faq_01 | delivery | we deliver jollof rice and other meals across enugu within one hour using our dispatch riders |
| faq_02 | payment | you can pay with cash bank transfer or pos card when your food arrives |
| faq_03 | menu | our menu has jollof rice fried rice egusi soup pounded yam and grilled chicken |
| faq_04 | hours | we are open every day from eight in the morning until ten at night |
| faq_05 | location | our kitchen is at twelve ogui road near the market in enugu |
| faq_06 | booking | you should place large party orders at least two days before your event |
| faq_07 | allergies | tell us about any food allergy before you order and we will avoid that ingredient |
| faq_08 | packaging | every takeaway meal comes in a sealed microwave safe pack with cutlery |
| faq_09 | catering | we cater weddings birthdays and office parties with a minimum of fifty plates |
| faq_10 | refunds | if your order arrives cold or damaged call us within thirty minutes for a refund or replacement |

### 8 Background Sentences

These say similar things in everyday words and are used only for Word2Vec training; they are **not** stored in ChromaDB.

1. our dispatch riders have hot meals brought to your door in less than an hour
2. you can settle your bill with cash transfer or card when the food reaches you
3. we cook jollof rice swallow and chicken for lunch and dinner
4. the kitchen opens at eight in the morning and closes at ten at night every day
5. find our kitchen beside the main market on ogui road in enugu
6. book your party food at least two days early so we can prepare enough
7. warn us if any ingredient can make you sick so we keep it out of your plate
8. every takeaway meal is packed in a tight container with spoon and fork

---

## Task 2: Build the Search Engine

### 1. Train Word2Vec on FAQs + background sentences together

- Training corpus: 10 FAQ texts + 8 background sentences = 18 sentences
- Tokenization: lowercase, regex `[a-z0-9]+` (punctuation removed)
- Parameters: `vector_size=50`, `window=10`, `min_count=1`, `sg=1` (skip-gram), `epochs=300`, `workers=1`, `seed=42`
- Vocabulary size after training: 144 words

### 2. Turn each FAQ into a sentence vector

Each sentence is converted to the mean of its known content-word Word2Vec vectors. Stopwords (`the`, `you`, `do`, `my`, ...) are dropped before averaging so common words that appear in every FAQ do not dominate the vector. If a question contains no known content word, it has no sentence vector and is treated as out of scope.

### 3. Store only the FAQs in ChromaDB with cosine distance

- PersistentClient path: `chroma_db/`
- Collection: `mama_chidi_faqs`
- Collection configuration: `hnsw.space = "cosine"`
- Stored items: **10** (the 10 FAQs only, each with `id`, document text, embedding and `category` metadata)
- Background sentences are used for training only and are never added to the collection.

---

## Task 3: Test It

Keyword search baseline: lowercase tokenization, stopword removal, then count the number of content words shared between the question and each FAQ. Ties are broken by FAQ id order; zero shared words means no match.

### Results Table

| Question | Expected FAQ | Semantic top result | Keyword top result | Which did better? |
|---|---|---|---|---|
| how do i get food brought to my door | faq_01 (delivery) | faq_01 (delivery), distance 0.293 | faq_02 (payment), 1 matched word (`food`) | Semantic |
| how can i settle my bill | faq_02 (payment) | faq_02 (payment), distance 0.022 | no match | Semantic |
| what do you cook for lunch and dinner | faq_03 (menu) | faq_03 (menu), distance 0.154 | no match | Semantic |
| my food reached me spoilt what do i do | faq_10 (refunds) | faq_02 (payment), distance 0.168 | faq_02 (payment), 1 matched word (`food`) | Neither |

Notes on the questions:

- **All four questions share no important word** with their expected FAQ (the task only requires at least two). For example:
  - Q1 content words: `food`, `brought`, `door` - none appear in faq_01 (`deliver`, `jollof`, `rice`, `meals`, `enugu`, `hour`, `dispatch`, `riders`, ...).
  - Q2 content words: `settle`, `bill` - none appear in faq_02 (`pay`, `cash`, `bank`, `transfer`, `pos`, `card`, `food`, `arrives`).
  - Q3 content words: `cook`, `lunch`, `dinner` - none appear in faq_03 (`menu`, `jollof`, `rice`, `fried`, `egusi`, `soup`, `pounded`, `yam`, `grilled`, `chicken`).
- Semantic search correctly answers Q1, Q2 and Q3. Q2 and Q3 have no exact keyword match at all; Q1's keyword search is misled by the generic word `food`.
- Q4 fails for both methods. The model's known content words for Q4 are only `['food']`: `reached` is not in the vocabulary (the training data has `reaches`) and `spoilt` never appeared in training. `food` appears in faq_02 (payment) and faq_07 (allergies), so the query is pulled to faq_02 instead of faq_10 (refunds).

---

## Task 4: Reflect

Semantic search did better on Q1, Q2 and Q3, where the customer described the answer in everyday words that share no important word with the target FAQ, and the background sentences supplied the bridge words such as brought, door, settle, bill, cook, lunch and dinner. Keyword search missed all three because it only counts exact shared words, so it returned the payment FAQ for Q1 simply because of the generic word food, and returned no match at all for Q2 and Q3. Semantic search failed on Q4: the question used reached and spoilt, but the training data only contained reaches (in background sentence 2) and never contained spoilt, so the model ignored both words and represented the question with food alone. Since food appears in the payment and allergies FAQs, the question was pulled to faq_02 (payment) instead of faq_10 (refunds), and keyword search made the same wrong choice. To improve it I would add more FAQs and background sentences with common word forms such as reached, spoilt, delivery and close, add stemming or lemmatization, or switch to FastText so unseen word forms still receive vectors. I would also enlarge the training corpus and downweight very common words such as food (for example with TF-IDF-weighted sentence vectors), because with only 18 sentences the embeddings are noisy and the same word-form mismatch is likely to happen again.

---

## Bonus: Distance Limit and Fallback

ChromaDB cosine distance is `1 - cosine similarity`: 0 means identical direction and 2 means opposite direction.

In `semantic_search()`:

1. If the question has no content word known to Word2Vec, there is no query vector, so we return the fallback.
2. Otherwise, ChromaDB returns the closest FAQ and its cosine distance. If `distance > DISTANCE_LIMIT` (0.45), we print **`I'm not sure, please contact support`** instead of the FAQ.

### How the distance limit (0.45) was chosen

I measured the best-match cosine distance for genuine in-domain questions:

| Question (in-domain) | Best FAQ | Best distance |
|---|---|---|
| how do i get food brought to my door | faq_01 | 0.2935 |
| how can i settle my bill | faq_02 | 0.0217 |
| what do you cook for lunch and dinner | faq_03 | 0.1541 |
| my food reached me spoilt what do i do | faq_02 | 0.1677 |
| can you deliver to my house | faq_01 | 0.0183 |
| do you cook for weddings | faq_09 | 0.1170 |
| where is your kitchen | faq_05 | 0.0480 |
| what if my food is cold when it arrives | faq_10 | 0.0895 |

The largest best-match distance among these on-topic questions is **0.2935** (Q1). I set the limit to **0.45** (cosine similarity 0.55), leaving about 0.16 of headroom above the largest true on-topic distance so that valid paraphrases are not rejected, while clearly far matches are sent to the fallback.

### Demonstration

| Question | Known content words | Best result before cutoff | Output |
|---|---|---|---|
| do you sell car tyres and engine oil | none | no vector | `I'm not sure, please contact support` |
| what is the price of a laptop | none | no vector | `I'm not sure, please contact support` |
| can i open a savings account with your bank | `open`, `bank` | faq_02, distance 0.1835 | returns faq_02 (limitation) |

The third query shows a limitation of this tiny model: even though the question is out of scope, it shares the known words `open` and `bank` with the corpus, so its vector is close to faq_02 and the distance cutoff does not trigger. A larger training corpus, a check on the fraction of out-of-vocabulary content words, or a model with subword/context embeddings (for example FastText or a sentence transformer) would make the fallback more reliable.
