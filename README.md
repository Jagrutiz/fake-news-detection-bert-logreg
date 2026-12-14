# Fake News Detection using BERT + Logistic Regression

A text classifier that combines BERT embeddings with Logistic Regression to detect fake news. I built it to understand how transformer embeddings represent text, and to see whether a lightweight classical model can perform well on top of them.

## Results

| Metric | Result |
|---|---|
| Accuracy | **97.83%** (587 of 600 test articles correct) |
| Precision, recall, F1 | 0.98 for both classes |
| Confusion matrix | 303 fake and 284 real correct; 7 fake and 6 real misclassified |
| Test set | 600 articles (20% held-out split) |

## Dataset

The [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle (44,898 articles labelled real or fake). I used a random sample of 3,000 articles (1,575 fake and 1,425 real) to keep training time reasonable on a free Colab GPU. The sample was split 80/20 into 2,400 training and 600 test articles.

## Approach

1. Cleaned the text (lowercased, removed URLs, punctuation, numbers and extra spaces)
2. Passed each article through a pre-trained `bert-base-uncased` model and took the CLS token embedding (a 768-dimensional vector). Each article was truncated to its first 128 tokens.
3. Trained a Logistic Regression classifier on these embeddings
4. Evaluated on the held-out 20% test split

## Quick Check on My Own Headlines

I also tried a few headlines I wrote myself. An obviously fake one ("Aliens land in New York and take over White House, government confirms") was flagged as fake with 98.7% confidence. A plausible real one ("Scientists confirm water found on Mars in new NASA study") was classified as real, but with only about 56% confidence. A single headline gives the model little to work with. This is an informal check, not an evaluation.

## Limitations

- This dataset is known to be easy. Real articles often begin with a news-agency tag such as "(Reuters)", and my cleaning step keeps those words, so the model may be using them as a shortcut. High accuracy here may not carry over to other news sources.
- The dataset contains many duplicate articles (about 38,600 unique texts out of 44,898). I did not remove them before splitting, so some test articles may also appear in the training data.
- Only a 3,000-article sample was used, with a single train/test split and no cross-validation.
- Only the first 128 tokens of each article are used.
- BERT was used as a frozen feature extractor and was not fine-tuned.

## Tech Stack

Python · PyTorch · Hugging Face Transformers (BERT) · scikit-learn · pandas

## How to Run

1. Install the dependencies:
   ```
   pip install transformers torch scikit-learn pandas
   ```
2. Download the dataset from Kaggle (link above) and place `Fake.csv` and `True.csv` in the same folder as the notebook.
3. Open `fake_news_detection.ipynb` in Jupyter or Google Colab and run all cells in order. A GPU is recommended for faster BERT embeddings.

The trained classifier is saved as `logreg_model.pkl`.

## What I'd Improve Next

- Remove duplicate articles before splitting, and strip the news-agency tags from the text
- Train on the full dataset instead of a sample, with cross-validation
- Fine-tune BERT instead of using frozen embeddings
- Test on a different news dataset to check how well it generalises
- Deploy it as a small web app

## Author

Jagruti Zunjarrao
[GitHub](https://github.com/Jagrutiz) · [LinkedIn](https://www.linkedin.com/in/jagruti-zunjarrao-b89b90339) · jagrutizunjarrao31@gmail.com
