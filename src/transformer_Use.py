from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import pipeline

model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

nlp = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

texts = [
    "I love this movie!",
    "This product is terrible."
]

for text in texts:
    result = nlp(text)[0]
    print(f"{text} → {result['label']} (score: {result['score']:.4f})")
