# Image captioning with MobileNetV2 and visual attention

What happens when an image captioner attends to the black bars around a resized photo? I compared five LSTM decoders using the same frozen CNN features. Scaling the attention scores reduced the average weight on padded regions from **62.93% to 34.31%** on validation. With beam width three, the scaled model reached **0.0747 corpus BLEU-4** on 600 test images.

[Training notebook](captioning.ipynb) · [Inference notebook](demo.ipynb) · [PDF report](reports/experiment.pdf) · [Score table](results/scores.csv) · [Demo outputs](results/demo.csv)

![Validation BLEU-4 and percentage of greedy attention on padded positions](assets/validation.png)

## What the model actually said

These are verbatim outputs from a separate four-photo demonstration of model D with beam width three. They do not enter the reported BLEU scores. The first column describes the scene for readers who do not have the photos.

| Scene | Generated caption | Observation |
|---|---|---|
| Two dancers in a street | “a woman in a red shirt is standing on a playground” | The action and location are wrong. |
| A brown dog jumping among tennis balls | “a brown dog jumps after a soccer ball” | The model gets the action but changes the type of ball. |
| Children behind a desk | “a group of women are sitting in the ground” | It recognises a group but misidentifies the people. |
| Children in a pool | “a group of children in a pool” | The subject and setting match. |

## From a photograph to a sentence

1. **Split by image.** The course dataset has 6,000 JPEGs and five English captions per photo. For each photo, I scored each caption against the other four using sentence BLEU-4 with NLTK smoothing method 1. I kept the first highest-scoring candidate. This favours common wording and discards some detail. Seed 42 gives 4,800 training, 600 validation and 600 test images.
2. **Encode the text.** The training captions yield 2,972 vocabulary entries, including padding, unknown, start and stop tokens. About 2.89% of validation content words were unknown. A learned embedding maps each token to 128 values. [Inspect raw caption lengths](assets/lengths.png).
3. **Encode the image.** Resize with padding to 224 × 224, then apply MobileNetV2 preprocessing. Keras loads ImageNet weights with the classification head removed. The frozen encoder produces 7 × 7 × 1,280 features, cached once. Only the decoder trains.
4. **Predict the next token.** Two dense layers convert the global average of the image features into the LSTM’s initial hidden and cell states. Model A sends each 256-value hidden state directly to dropout and the vocabulary classifier. B–E also project 49 regions to 256 values and concatenate the visual context with the original hidden state. The classifier then receives 512 values per step.
5. **Optimise and decode.** I used Adam at an initial learning rate of 0.001, dropout of 0.4, batches of 32 and up to 30 epochs. Sparse cross-entropy ignores padded targets. The lowest validation loss selects the checkpoint for each run. Greedy search retains one prefix. Beam search keeps up to three, ranked by cumulative log probability. [Compare learning curves](assets/training.png).

### Decoder architectures

![Model A initialises the LSTM with a global feature vector](assets/global.png)

*AI-generated diagram from the project notebook. Model A uses only the global image summary to initialise the recurrent states.*

![Models B through E use the LSTM sequence as queries over projected regions](assets/attention.png)

*AI-generated diagram from the project notebook. B–E use a separate visual context at each prediction step. T is the number of input tokens.*

## Why the black bars matter

Let H contain the hidden states and R the 49 projected image regions. The model calculates attention and context as follows, with softmax across regions.

$$A = \operatorname{softmax}(HR^\top / s + M), \qquad Z=AR$$

B uses a divisor of 1 and no mask. D divides by the square root of the key dimension, √256 = 16. For C and E the mask excludes positions whose centres fall outside the resized photo. All variants still use the full grid for their initial states. Neighbouring CNN features can share information, so a padded centre does not imply a feature contains only black pixels.

| Validation variant | Greedy BLEU-4 | Beam 3 BLEU-4 | Greedy attention on padding |
|---|---:|---:|---:|
| B · Original | 0.0613 | 0.0617 | 62.93% |
| C · Masked | 0.0513 | 0.0631 | 0.00% |
| D · Scaled | **0.0636** | **0.0660** | 34.31% |
| E · Masked and scaled | 0.0567 | 0.0608 | 0.00% |

For each word, I summed attention on padded centres, averaged across words, then averaged across the 600 validation images. Uniform attention would assign 27.48% there. This is a geometric baseline. The percentages above come from greedy captions and can change with the prefix.

![Attention on padded centres across the same word prefixes for four models](assets/padding.png)

In this example, I replayed model D’s beam-search caption through all four models. The labels show the words D generated. At “shirt”, every model has received “a man in a red”. B moves from almost no attention on padding at “shirt” to almost all of it at “is”. The dashed line represents 14 of 49 centres for this one photograph.

## Held-out results

| Decoder | Trainable parameters | Greedy BLEU-4 | Beam 3 BLEU-4 |
|---|---:|---:|---:|
| A · Global LSTM | 2,194,332 | 0.0524 | 0.0589 |
| B · Visual attention | 3,283,100 | 0.0599 | 0.0673 |
| D · Scaled attention | 3,283,100 | Not evaluated | **0.0747** |

After comparing B–E on validation, I tested D with the selected search setting. Its absolute gain over B was 0.0074. A and B have different parameter counts, which complicates attribution. B and D have equal parameter counts. Results describe one run, with no estimate of variation across training seeds.

Corpus BLEU-4 pools clipped counts of one- to four-word sequences across images and applies a length penalty. I used one selected reference per image, without smoothing. A score of 0.0747 is not a percentage of correct captions. Datasets evaluated with five references use a different protocol. The qualitative errors above also show why word overlap cannot establish visual accuracy.

## Run locally

Use Python 3.12. Start in the repository root. A GPU is recommended. The first encoder run needs internet access to download the Keras weights. Dependencies specify compatible ranges rather than an exact snapshot of the original Colab environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab captioning.ipynb
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The current directory is the default working directory. To keep all data and run files outside the repository, set `CAPTION_ROOT` to an existing absolute directory before launching Jupyter.

```text
CustomDataset/
  Dataset/
    img_0001.jpg
    ...
  text/
    dataset.txt
    token.txt
DemoImages/
  photo.jpg
```

Use an authorised copy of the course dataset. Put one filename per line in `dataset.txt`. Each line in `token.txt` contains a filename, a caption index from 0 to 4, a tab and the caption. Example syntax with illustrative text:

```text
img_0001.jpg#0	A player kicks a ball.
```

1. Run the training notebook from a fresh kernel. Feature extraction uses batches of 64. The float32 maps alone need about 1.5 GB plus runtime overhead. Allow additional disk space for checkpoints. Only load pickle caches you produced yourself. Use a fresh working directory when changing the dataset or preprocessing. Rerunning training overwrites checkpoints in that directory.
2. Keep `attention_variant_D.keras`, `attention_variant_D.sha256` and `vocabulary.json` from the same run. The signature checks token order. No trained decoder is bundled.
3. Put your own JPEG or PNG files in `DemoImages/`. Run [demo.ipynb](demo.ipynb) with the same working directory. It only needs the three files above, your images and MobileNetV2 weights. Repeat the final cell after adding photos.

## Credits and data

**Octavian Popuiac · Universidade do Algarve · Generative AI, Lab 4**

- **CNN** — Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov and Liang-Chieh Chen, Google, [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381). I used [Keras Applications](https://keras.io/api/applications/mobilenet/) with [ImageNet](https://www.image-net.org/) weights. The package does not redistribute the encoder or claim its training.
- **Captioning and attention** — [Xu et al., Show, Attend and Tell](https://arxiv.org/abs/1502.03044), [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [Keras Attention](https://keras.io/api/layers/attention_layers/attention/).
- **Evaluation** — [Papineni et al., BLEU](https://aclanthology.org/P02-1040/) and [NLTK BLEU implementation](https://www.nltk.org/api/nltk.translate.bleu_score.html).
- **Data** — CustomDataset and demonstration inputs came from the course. The original photographs and annotation files are excluded. The saved plots and model predictions document my experiments. ChatGPT and Codex assisted with code, figures and documentation.
