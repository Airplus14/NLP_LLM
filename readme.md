# Neural Machine Translation: RNN vs. Transformer

ID:250010035

This repository contains the implementation of Chinese-to-English machine translation models using **RNN (LSTM/GRU)** and **Transformer** architectures, along with fine-tuning experiments using a pretrained **T5** model.

## 1. Project Structure

```text
NLP_LLM_FINAL/
├── data/                    # Dataset storage and preprocessed files
│   ├── RNN_Preprocess/      # Preprocessed data for RNN models
│   ├── T5_Preprocess/       # Tokenized data for T5 fine-tuning
│   ├── Transformer_Preprocess/ # Preprocessed data for Transformer models
│   ├── train_100k.jsonl     # Large training set (~100k samples)
│   ├── train_10k.jsonl      # Small training set (~10k samples)
│   ├── valid.jsonl          # Validation set (500 samples)
│   └── test.jsonl           # Test set (200 samples)
├── models/                  # Training outputs and saved weights
ablation studies
├── utils/                   # Utility scripts for processing and testing
│   ├── preprocess.py        # General data cleaning and processing
│   ├── T5_Preprocess.py     # Specific tokenization for T5
│   ├── test_model.py        # Inference script to evaluate trained models
│   └── test_t5_model.py     # Inference script for the T5 model
├── nmt_rnn_parallel.py      # Main training/validation script for RNN
├── nmt_transformer_...py    # Main training/validation scripts for Transformer
├── nmt_t5.py                # Fine-tuning script for the T5 model
└── readme.md                # Project documentation
```

## 2. Requirements and Installation
- Python 3.x
- PyTorch
- Jieba (for Chinese word segmentation)
- NLTK or SentencePiece (for English tokenization)
- Transformers (for T5-base model weights)


## 3. Usage Instructions

Important: All Python scripts must be executed from the project root directory to ensure correct path resolution.

For example:

```bash
python utils/preprocess.py
python nmt_rnn_parallel.py
```

The model and experimental results have been uploaded to Google Drive due to file size limitations.  The link is provided here:

https://drive.google.com/drive/folders/1tgm08oog94EgQS4s-pLvmI-LK_pnL5YE?usp=sharing