# Bidirectional Amharic–Afaan Oromo Neural Machine Translation

A research and development project focused on building a bidirectional neural machine translation system between **Amharic** and **Afaan Oromo** using a Transformer-based deep learning architecture.

The project aims to support translation in both directions:

- Amharic → Afaan Oromo
- Afaan Oromo → Amharic

It includes data preprocessing, tokenizer development, model training, evaluation, and an API-based translation interface.

## Project Objectives

- Develop a bidirectional Amharic–Afaan Oromo translation model.
- Build a consistent preprocessing pipeline for both languages.
- Train and evaluate a Transformer-based neural machine translation model.
- Provide a translation interface through an API and frontend.
- Support further research and improvement of low-resource Ethiopian language translation.

## System Architecture

The project consists of the following major components:

1. **Data Processing:** Preparing, cleaning, and organizing parallel Amharic and Afaan Oromo text.
2. **Tokenization:** Using a SentencePiece tokenizer to process text into model tokens.
3. **Neural Machine Translation:** Implementing a bidirectional Transformer model.
4. **Training:** Training the model using the prepared parallel dataset.
5. **Evaluation:** Assessing translation performance using evaluation metrics and test predictions.
6. **Translation API:** Providing backend services for translation requests.
7. **Frontend:** Providing a user interface for interacting with the translation system.

## Project Structure

```text
AM-OR-BIDIRECTIONAL/
│
├── api/
│   ├── frontend/
│   ├── main.py
│   ├── model_service.py
│   └── requirements.txt
│
├── checkpoints/
│
├── data/
│   └── reports/
│
├── database/
│   └── init_database.py
│
├── evaluation/
│
├── kaggle_package_build/
│
├── scripts/
│
├── src/
│   ├── config.py
│   ├── dataset_bidirectional.py
│   ├── evaluate_bidirectional.py
│   ├── train_bidirectional.py
│   ├── transformer_enhanced.py
│   └── translate_bidirectional.py
│
├── tokenizer/
│   ├── bidirectional_sp.model
│   ├── bidirectional_sp.vocab
│   └── bidirectional_sp.metadata.json
│
├── requirements.txt
└── README.md