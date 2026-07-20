"""
nlp_pipeline.py
===============
Advanced ML Project — NLP Pipeline with DistilBERT, GPT-2 & LangChain
ShadowFox Internship | ML Projects Portfolio

This script demonstrates a state-of-the-art NLP pipeline combining:

    1. **DistilBERT Fine-tuning** — Fine-tune ``distilbert-base-uncased`` on
       the IMDB sentiment dataset for binary sequence classification.
    2. **Evaluation** — Report accuracy, precision, recall, and F1 on the
       held-out test set, with a training-loss plot.
    3. **Inference** — Run sentiment predictions on custom text examples.
    4. **GPT-2 Text Generation** — Generate creative continuations of prompts
       using a pre-trained GPT-2 language model.
    5. **LangChain Integration** — Chain a HuggingFace pipeline with a
       LangChain ``PromptTemplate`` to answer open-ended questions.

Usage
-----
    python nlp_pipeline.py

Requirements
------------
    pip install torch transformers datasets tqdm scikit-learn matplotlib
    pip install langchain langchain-community
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GPT2LMHeadModel,
    GPT2Tokenizer,
    pipeline,
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Device configuration
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------

def load_imdb_data(
    train_size: int = 2000,
    test_size: int = 1000,
    seed: int = 42,
) -> tuple:
    """Load and subsample the IMDB sentiment dataset.

    Parameters
    ----------
    train_size : int
        Number of training examples to use.
    test_size : int
        Number of test examples to use.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[DatasetDict, DatasetDict]
        Subsampled train and test splits.
    """
    dataset  = load_dataset("imdb")
    train_ds = dataset["train"].shuffle(seed=seed).select(range(train_size))
    test_ds  = dataset["test"].shuffle(seed=seed).select(range(test_size))
    print(f"[INFO] IMDB dataset loaded — train: {len(train_ds)}, test: {len(test_ds)}")
    return train_ds, test_ds


# ---------------------------------------------------------------------------
# 2. DistilBERT Fine-tuning
# ---------------------------------------------------------------------------

def tokenize_dataset(
    train_ds,
    test_ds,
    model_name: str = "distilbert-base-uncased",
    max_length: int = 128,
) -> tuple:
    """Tokenise both splits and format them as PyTorch tensors.

    Parameters
    ----------
    train_ds, test_ds :
        Raw HuggingFace dataset splits.
    model_name : str
        HuggingFace model identifier for the tokenizer.
    max_length : int
        Maximum token sequence length (truncation/padding target).

    Returns
    -------
    tuple
        (tokenised_train_ds, tokenised_test_ds, tokenizer)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def _tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"], padding="max_length", truncation=True, max_length=max_length
        )

    train_ds = train_ds.map(_tokenize, batched=True)
    test_ds  = test_ds.map(_tokenize, batched=True)

    columns = ["input_ids", "attention_mask", "label"]
    train_ds.set_format("torch", columns=columns)
    test_ds.set_format("torch", columns=columns)

    return train_ds, test_ds, tokenizer


def fine_tune_distilbert(
    train_ds,
    model_name: str = "distilbert-base-uncased",
    num_epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
) -> tuple:
    """Fine-tune a DistilBERT classifier on the training set.

    Parameters
    ----------
    train_ds :
        Tokenised training dataset (PyTorch format).
    model_name : str
        HuggingFace model identifier.
    num_epochs : int
        Number of training epochs.
    batch_size : int
        Mini-batch size.
    learning_rate : float
        AdamW learning rate.

    Returns
    -------
    tuple
        (fine-tuned model, list of per-step loss values)
    """
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    optimizer    = AdamW(model.parameters(), lr=learning_rate)

    loss_values: list[float] = []
    model.train()

    print(f"\n[INFO] Fine-tuning {model_name} for {num_epochs} epoch(s)...")
    for epoch in range(num_epochs):
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}", leave=True)
        for batch in loop:
            optimizer.zero_grad()
            outputs = model(
                input_ids      = batch["input_ids"].to(DEVICE),
                attention_mask = batch["attention_mask"].to(DEVICE),
                labels         = batch["label"].to(DEVICE),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()

            loss_values.append(loss.item())
            loop.set_postfix(loss=f"{loss.item():.4f}")

    return model, loss_values


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------

def evaluate_classifier(
    model,
    test_ds,
    batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate the fine-tuned classifier on the test set.

    Parameters
    ----------
    model :
        Fine-tuned DistilBERT model.
    test_ds :
        Tokenised test dataset (PyTorch format).
    batch_size : int
        Mini-batch size for inference.

    Returns
    -------
    dict[str, float]
        Dictionary with keys: accuracy, f1, precision, recall.
    """
    test_loader = DataLoader(test_ds, batch_size=batch_size)
    model.eval()
    all_preds:  list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            outputs = model(
                input_ids      = batch["input_ids"].to(DEVICE),
                attention_mask = batch["attention_mask"].to(DEVICE),
            )
            preds = torch.argmax(outputs.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["label"].numpy())

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary"
    )
    acc = accuracy_score(all_labels, all_preds)

    metrics = {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

    print("\n=== DistilBERT Classification Results ===")
    for k, v in metrics.items():
        print(f"  {k.capitalize():<12}: {v:.4f}")

    return metrics


def plot_training_loss(loss_values: list[float]) -> None:
    """Plot the per-step training loss curve.

    Parameters
    ----------
    loss_values : list[float]
        Loss recorded at each training step.
    """
    plt.figure(figsize=(9, 4))
    plt.plot(loss_values, color="steelblue", linewidth=0.8, alpha=0.8)
    plt.title("DistilBERT Training Loss", fontweight="bold")
    plt.xlabel("Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 4. Sentiment Inference
# ---------------------------------------------------------------------------

def predict_sentiment(
    texts: list[str],
    model,
    tokenizer,
    max_length: int = 128,
) -> list[str]:
    """Run sentiment inference on a list of text examples.

    Parameters
    ----------
    texts : list[str]
        Input text strings to classify.
    model :
        Fine-tuned DistilBERT model.
    tokenizer :
        The matching HuggingFace tokenizer.
    max_length : int
        Maximum sequence length for tokenisation.

    Returns
    -------
    list[str]
        Predicted sentiment labels (``"POSITIVE"`` or ``"NEGATIVE"``).
    """
    model.eval()
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        preds   = torch.argmax(outputs.logits, dim=1).cpu().numpy()

    return ["POSITIVE" if p == 1 else "NEGATIVE" for p in preds]


# ---------------------------------------------------------------------------
# 5. GPT-2 Text Generation
# ---------------------------------------------------------------------------

def load_gpt2_pipeline(model_name: str = "gpt2", max_length: int = 100):
    """Load a GPT-2 text-generation pipeline.

    Parameters
    ----------
    model_name : str
        HuggingFace GPT-2 model variant.
    max_length : int
        Maximum token length for generated sequences.

    Returns
    -------
    transformers.Pipeline
        A ``text-generation`` pipeline.
    """
    gen_model     = GPT2LMHeadModel.from_pretrained(model_name)
    gen_tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    gen_tokenizer.pad_token = gen_tokenizer.eos_token
    return pipeline(
        "text-generation",
        model=gen_model,
        tokenizer=gen_tokenizer,
        max_length=max_length,
    )


def generate_text(gen_pipeline, prompts: list[str]) -> None:
    """Generate and print text continuations for each prompt.

    Parameters
    ----------
    gen_pipeline :
        A ``text-generation`` HuggingFace pipeline.
    prompts : list[str]
        Input prompts to complete.
    """
    print("\n=== GPT-2 Text Generations ===")
    for prompt in prompts:
        output = gen_pipeline(prompt, num_return_sequences=1)[0]["generated_text"]
        print(f"\nPrompt   : {prompt}")
        print(f"Generated: {output}")


# ---------------------------------------------------------------------------
# 6. LangChain Integration
# ---------------------------------------------------------------------------

def run_langchain(gen_pipeline) -> None:
    """Demonstrate LangChain prompt chaining with the GPT-2 pipeline.

    Parameters
    ----------
    gen_pipeline :
        A ``text-generation`` HuggingFace pipeline.
    """
    from langchain.chains import LLMChain
    from langchain.prompts import PromptTemplate
    from langchain_community.llms import HuggingFacePipeline

    llm    = HuggingFacePipeline(pipeline=gen_pipeline)
    prompt = PromptTemplate(
        template="Write a creative and insightful reply to: {question}",
        input_variables=["question"],
    )
    chain  = LLMChain(llm=llm, prompt=prompt)

    question = "What is the future of AI in education?"
    print("\n=== LangChain Integration ===")
    print(f"Question : {question}")
    print(f"Response : {chain.run(question)}")


# ---------------------------------------------------------------------------
# 7. Research Discussion
# ---------------------------------------------------------------------------

RESEARCH_QUESTIONS = [
    "1. How well does DistilBERT capture sentiment context compared to GPT-2 in free text?",
    "2. Does GPT-2 demonstrate creativity at the cost of factual consistency?",
    "3. How does fine-tuning impact classification accuracy vs. using a pre-trained model only?",
    "4. What are the trade-offs between model interpretability and performance?",
]


def print_research_questions() -> None:
    """Print research discussion questions to stdout."""
    print("\n=== Research Discussion Questions ===")
    for q in RESEARCH_QUESTIONS:
        print(f"  {q}")


# ---------------------------------------------------------------------------
# 8. Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the full NLP pipeline."""

    # --- IMDB data ---
    train_ds, test_ds = load_imdb_data(train_size=2000, test_size=1000)

    # --- Tokenise ---
    train_ds, test_ds, tokenizer = tokenize_dataset(train_ds, test_ds)

    # --- Fine-tune DistilBERT ---
    model, loss_values = fine_tune_distilbert(train_ds)

    # --- Evaluate ---
    evaluate_classifier(model, test_ds)
    plot_training_loss(loss_values)

    # --- Inference examples ---
    examples = [
        "I absolutely loved this movie! The story was captivating.",
        "This film was painfully boring and far too long.",
        "A masterpiece of storytelling and visual artistry.",
        "Completely disappointed — not worth watching.",
    ]
    labels = predict_sentiment(examples, model, tokenizer)
    print("\n=== Sentiment Inference Examples ===")
    for text, label in zip(examples, labels):
        print(f"  [{label}]  {text}")

    # --- GPT-2 text generation ---
    gen_pipeline = load_gpt2_pipeline()
    prompts = [
        "Artificial Intelligence will reshape the future because",
        "The most inspiring scientific discovery of our time is",
    ]
    generate_text(gen_pipeline, prompts)

    # --- LangChain ---
    run_langchain(gen_pipeline)

    # --- Research questions ---
    print_research_questions()


if __name__ == "__main__":
    main()
