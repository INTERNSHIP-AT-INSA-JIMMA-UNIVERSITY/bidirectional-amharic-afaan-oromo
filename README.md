# Bidirectional Amharic ↔ Afaan Oromo Translation (Version 2)

## What we did
We built one Transformer model that translates in both directions:
Amharic → Afaan Oromo and Afaan Oromo → Amharic.

1. Prepared parallel sentence pairs: 189,074 training, 23,664 validation, 23,687 test.
2. Trained the model on Kaggle. Training stopped early at epoch 37.
3. Chose epoch 30, which had the lowest validation loss (2.902).
4. Built a web page and API with FastAPI.
5. Deployed the website on Vercel.

## Validation results (epoch 30, 2,000 examples)
| Direction | BLEU | chrF |
|---|---:|---:|
| Amharic → Afaan Oromo | 31.56 | 60.89 |
| Afaan Oromo → Amharic | 22.54 | 43.44 |

## Links
- Website: https://bidirectional-amharic-afaan-oromo-v.vercel.app
- Model: https://huggingface.co/Hunde123INSA/BIDIRECTIONAL_SECOND_80

## Build the website folder
Put `best_transformer.pt` in `checkpoints/second_80/`, then run:

    python make_web.py

## Limitations
This is a research model. Translations can be wrong, so check important text
with a fluent speaker.