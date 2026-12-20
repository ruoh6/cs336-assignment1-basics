# `cs336_basics` Package Guide

For complete instructions on TinyStories data preparation, mirror downloads, BPE training, `.npy` generation, language model training, and checkpoint resume, see [README.md](../README.md#tinystories-end-to-end-workflow) in the repository root.

Main entry points:

| Module | Purpose |
|---|---|
| `python -m cs336_basics.prepare_tinystories` | Download TinyStories, train BPE, and generate vocabulary/merge artifacts and train/validation `.npy` files |
| `python -m cs336_basics.main_train_model` | Train the Transformer language model with the default configuration, evaluation, checkpoints, and resume support |
| `python -m cs336_basics.train_bpe` | Train byte-level BPE on a text file as a standalone stage |
| `python -m cs336_basics.main_tokenizer` | Encode one text file using existing vocabulary and merge artifacts |
