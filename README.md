# Fake News Detection using BERT + Logistic Regression

This is a project I built to explore how transformer-based embeddings 
(BERT) can be combined with a simple classical ML model to detect fake 
news. I wanted to go beyond basic TF-IDF approaches and actually 
understand how BERT represents text, then see if a lightweight model 
like Logistic Regression could still perform well on top of it.

## Dataset
Used the Fake and Real News Dataset from Kaggle (by Clément Bisaillon) — 
around 44,000 news articles labeled as real or fake. I worked with a 
balanced sample of 3,000 articles to keep training time reasonable on a 
free Colab GPU.

## My Approach
1. Cleaned the text (lowercased, removed URLs, punctuation, extra spaces)
2. Passed each article through a pre-trained `bert-base-uncased` model 
   and extracted the CLS token embedding (a 768-dimensional vector 
   representing the article's meaning)
3. Trained a Logistic Regression classifier on top of these embeddings
4. Evaluated on a held-out 20% test split

## Results
- **Accuracy: 97.83%**
- Precision, Recall, and F1-score all around 0.98 for both classes

I also tested it on a few headlines I wrote myself. An obviously 
fake headline ("Aliens land in New York and take over White House") 
was correctly flagged with 98.7% confidence, while a plausible-sounding 
real headline ("Scientists confirm water found on Mars") was correctly 
classified but with much lower confidence (~56%) — which made sense to 
me since that headline alone doesn't give the model much to distinguish 
it from a fake one.

## Tech Stack
Python, PyTorch, Hugging Face Transformers (BERT), Scikit-learn, Pandas

## How to Run
1. Install dependencies: `pip install transformers torch scikit-learn pandas`
2. Open `fake_news_detection.ipynb` in Jupyter or Google Colab
3. Run all cells in order (GPU recommended for faster BERT embeddings)

## What I'd Improve Next
- Train on the full ~44k dataset instead of a sample
- Try fine-tuning BERT directly instead of using frozen embeddings
- Deploy it as a small web app so it's interactive
