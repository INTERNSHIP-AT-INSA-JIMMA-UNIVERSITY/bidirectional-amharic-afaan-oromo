# Bidirectional Amharic ↔ Afaan Oromo Translation (Version 2)

One Transformer encoder-decoder that translates in both directions.

## Data
189,074 training, 23,664 validation and 23,687 test sentence pairs.

## Result (best epoch 30, 2,000 validation examples)
| Direction | BLEU | chrF |
|---|---:|---:|
| Amharic → Afaan Oromo | 31.56 | 60.89 |
| Afaan Oromo → Amharic | 22.54 | 43.44 |

## Model
https://huggingface.co/Hunde123INSA/BIDIRECTIONAL_SECOND_80

## Use
Put `best_transformer.pt` in `checkpoints/second_80/`, then run:

    python -m src.translate_bidirectional --checkpoint checkpoints/second_80/best_transformer.pt --direction am_to_om --text "ዛሬ ጥሩ ቀን ነው።"