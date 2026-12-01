# Automated Headline Generation for Nepali News Articles

An abstractive summarization model that writes a short **headline** for a **Nepali news article**. It uses a **BiLSTM encoder–decoder with attention** and a pointer-generator copy mechanism, built in PyTorch.

> M.Sc. project (Informatics and Intelligent Systems Engineering), Institute of Engineering, Thapathali Campus, Tribhuvan University. August 2024.
> **Author:** Bishal Maharjan (THA078MSISE003) · **Supervisor:** Er. Himalaya Kakshapati

---

## Overview

Text summarization takes two main forms:

- **Extractive** summarization copies the most important sentences from the text.
- **Abstractive** summarization writes a new, shorter text that says the same thing.

Headline generation is an extreme version of abstractive summarization: a whole article becomes one short line. There has been very little work on this for Nepali, and there are few public datasets.

This project:

1. Builds a Nepali **article–headline dataset** by scraping Nepali news portals and adding data from secondary sources.
2. Trains a **sequence-to-sequence BiLSTM model with attention** to generate headlines.
3. Evaluates the generated headlines with **ROUGE-1, ROUGE-2 and ROUGE-L**.

### Use cases
- Writing headlines for newsrooms and blogs.
- Writing headlines quickly for live sports and finance news.
- Summarizing articles for news aggregators and social media posts.

---

## Model Architecture

```
Nepali article (tokens)
        │
        ▼
   Word embeddings (256-d)
        │
        ▼
┌──────────────────────────────┐
│ Encoder: Bidirectional LSTM  │  forward + backward hidden states
│ + reduce-state (Linear+ReLU) │
└──────────────────────────────┘
        │
        ▼
┌──────────────────────────────┐
│ Decoder: LSTMCell            │
│  • Intra-temporal attention  │  (over encoder states)
│  • Intra-decoder attention   │  (over previous decoder states)
│  • Pointer-generator (p_gen) │  generate from vocab OR copy from input
└──────────────────────────────┘
        │
        ▼
   Beam search (beam = 4)
        │
        ▼
   Generated headline
```

**Key components**
- **BiLSTM encoder.** Reads the article in both directions to capture context.
- **Intra-temporal attention.** Points the decoder at the relevant parts of the article and stops it focusing on the same tokens again and again.
- **Intra-decoder attention.** Lets the decoder look back at words it has already generated, which reduces repetition.
- **Pointer-generator.** Copies rare words and words outside the vocabulary (names, places) straight from the article.
- **Negative log-likelihood loss** for training and **beam search** for decoding.

---

## Dataset

Nepali has very few ready-made datasets, so a custom corpus was built.

**Primary sources** (web scraping and APIs)
Online Khabar · Nagarik Dainik · Nepali Times · Rajdhani Daily · Nepal Samacharpatra · OSNepal

**Secondary sources**
Social media data · News APIs · Government and institutional reports · Existing pre-labelled datasets

**Structure:** two parallel text files, one article per line and the matching headline on the same line of the other file.

| File | Content | Avg. length | Max length |
|---|---|---|---|
| `article.txt` | Article body | ~60.37 tokens | 199 tokens |
| `title.txt` | Headline | ~7.85 tokens | 29 tokens |

**Preprocessing:** text cleaning and Nepali tokenization with [`indic_nlp_library`](https://github.com/anoopkunchukuttan/indic_nlp_library). The data is then shuffled, converted to binary files (`train.bin`) and split into chunks of 1,000 examples each.

**Sample headlines**
- परराष्ट्रमन्त्री ज्ञवाली स्वीटजरल्याण्ड जाँदै
- काठमाडौंका निर्वाचन क्षेत्रहरूको मतगणना सुरु

---

## Training Configuration

| Parameter | Value | Purpose |
|---|---|---|
| `hidden_dim` | 512 | LSTM hidden state size |
| `emb_dim` | 256 | Word embedding size |
| `batch_size` | 200 | Training batch size |
| `max_enc_steps` | 55 | Maximum input (article) tokens |
| `max_dec_steps` | 15 | Maximum output (headline) tokens |
| `min_dec_steps` | 3 | Minimum headline length |
| `beam_size` | 4 | Beam search width |
| `vocab_size` | 50,000 | Vocabulary size |
| `lr` | 0.001 | Learning rate |
| `intra_encoder` | True | Intra-temporal attention on |
| `intra_decoder` | True | Intra-decoder attention on |

Checkpoints were saved every 5,000 iterations (`0005000.tar`, `0010000.tar`, `0015000.tar`). Each one stores the model weights, the optimizer state and the iteration number, so training can resume from it.

**Tech stack:** Python · PyTorch 1.13 · CUDA 11.6 · Pandas · Indic NLP Library · Google Colab (GPU)

### Project structure

```
data/
├── unfinished/     # Raw article/title text files
├── finished/       # Binary files built from text (train.bin, valid.bin)
├── chunked/        # Binaries split into 1,000-example chunks
│   ├── train/
│   ├── mainvalid/
│   └── test/
├── vocab           # Generated vocabulary file
savedmodels/        # Training checkpoints (*.tar)
```

---

## Results

Evaluated on **4,000 test samples**, taken as one randomly chosen chunk of the validation data.

| Metric | Recall | Precision | F-score |
|---|---|---|---|
| **ROUGE-1** | 0.5852 | 0.4139 | **0.4695** |
| **ROUGE-2** | 0.3464 | 0.2349 | **0.2680** |
| **ROUGE-L** | 0.5799 | 0.4097 | **0.4649** |

**What the scores show**
- **Recall is high:** the model captures most of the important words in the reference headline.
- **Precision is lower:** it also adds words that are not in the reference.
- **ROUGE-2 is weaker:** getting exact word pairs right in fluent order is harder than getting single words right.

### Example predictions

**✅ Exact match (ROUGE = 1.0).** An article about vehicle restrictions in Thamel:

| | Headline |
|---|---|
| Reference | ठमेलमा अत्यावश्यकबाहेक अरु सवारीसाधन प्रवेशमा रोक |
| Predicted | ठमेलमा अत्यावश्यकबाहेक अरु सवारीसाधन प्रवेशमा रोक |

**❌ Different focus (ROUGE = 0).** An article about the Nepal Army supporting development in Rolpa:

| | Headline |
|---|---|
| Reference | रोल्पाको विकास निर्माणमा सघाउँदै नेपाली सेना |
| Predicted | सेनाद्वारा रोल्पा शौचालय निर्माण |

The predicted headline is factually correct, but it picks out one detail (building a toilet) and misses the article's broader theme. This shows that the model does well on articles with one clear topic and struggles when an article covers several.

---

## Error Analysis

Common errors seen during inference:
1. **Numbers:** numbers in the headline are predicted wrongly.
2. **Words with several meanings:** the model picks the wrong meaning of a word.
3. **Misread context:** it focuses on a small detail instead of the main idea.
4. **Spacing:** word boundaries in Nepali are joined or split incorrectly.

**Likely causes:** the dataset does not cover enough of Nepali's variety and ambiguity, and the language itself is complex (diacritics, words that sound alike, meanings that depend on context).

## Future Work

- Grow the dataset and cover more news categories and sources.
- Try transformer-based models such as mBART, mT5 or Nepali BERT variants.
- Use pretrained Nepali word embeddings.
- Improve how numbers and named entities are handled.
- Add human evaluation of fluency alongside ROUGE.

---

## Citation

```bibtex
@mastersthesis{maharjan2024nepaliheadline,
  title  = {Automated Headline Generation for Nepali News Articles},
  author = {Maharjan, Bishal},
  school = {Institute of Engineering, Thapathali Campus, Tribhuvan University},
  year   = {2024},
  month  = {August},
  note   = {Project No. THA078MSISE003}
}
```

## Acknowledgements

Thanks to Er. Himalaya Kakshapati (supervisor, Facet Technology), Er. Dinesh Baniya Kshatri (M.Sc. coordinator), and the Department of Electronics and Computer Engineering, Thapathali Campus.
