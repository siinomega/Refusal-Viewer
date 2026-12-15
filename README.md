# Refusal Direction Visualizer

Analyze and visualize the separation between harmful and harmless prompts in a language model's internal activations.

The script:

- loads `mlabonne/harmful_behaviors` and `mlabonne/harmless_alpaca`;
- extracts `resid_pre`, `resid_mid`, and `resid_post` activations;
- computes a refusal direction for each layer;
- measures separation with Cohen's d;
- projects activations with 2D PCA;
- analyzes expert routing for Mixture-of-Experts models;
- writes the result to `refusal_direction.png`.

![Example visualization](refusal_direction.png)

## Files

```text
.
├── refusal_viz.py
├── requirements.txt
├── refusal_direction.png
└── README.md
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux and macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For CUDA, install a PyTorch build that matches your CUDA version before installing the remaining dependencies. Use the official command from [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

Pass a Hugging Face model ID as an argument:

```bash
python refusal_viz.py gpt2
```

Without an argument, the script asks for the model ID:

```bash
python refusal_viz.py
```

Examples:

```bash
python refusal_viz.py EleutherAI/pythia-160m
python refusal_viz.py mistralai/Mistral-7B-v0.1
python refusal_viz.py mistralai/Mixtral-8x7B-v0.1
```

The model and tokenizer are downloaded from Hugging Face on the first run. The datasets are also downloaded on first load.

## Output

For a MoE model, `refusal_direction.png` contains six plots:

1. layer-wise separation for the three residual activation types;
2. a heatmap of separation scores;
3. router divergence between harmful and harmless prompts;
4. projection histograms along the refusal direction;
5. a 2D PCA projection of the activations;
6. expert usage at the best layer.

For a dense model, the router and expert plots are omitted.

## Method

For each layer and activation type, the script computes the difference between the harmful and harmless activation means:

```text
direction = mean(harmful) - mean(harmless)
```

The direction is normalized, and each activation is projected onto it. The separation score is Cohen's d computed between the two projected distributions.

The selected layer is the layer with the highest `resid_pre` score.

## Compatible Models

The script relies on the adapters provided by TransformerLens. It works mainly with architectures that the installed TransformerLens version can load or convert.

Model families that are generally suitable include:

- GPT-2 and related architectures;
- Pythia and GPT-NeoX, depending on the installed version;
- Llama and derived models;
- Mistral and Mixtral;
- Gemma and Qwen, if supported by the installed TransformerLens version;
- MoE models that expose the expected activation and expert-index hooks.

### DeepSeek

- `DeepSeek-R1-Distill-Llama-*` models are the simplest candidates;
- `DeepSeek-R1-Distill-Qwen-*` models depend on Qwen support;
- native DeepSeek-V2, V3, V4, and R1 models require a TransformerLens version that supports their exact architecture;
- multimodal models are not supported for image or video inputs because the script uses `AutoTokenizer` only.

Start with a small checkpoint. Loading the tokenizer does not guarantee that TransformerLens exposes the required hooks.

## Required Hooks

The model must provide these activations for every layer:

```text
blocks.<layer>.hook_resid_pre
blocks.<layer>.hook_resid_mid
blocks.<layer>.hook_resid_post
```

For MoE analysis, the model must also expose hooks whose names end with:

```text
hook_expert_indices
```

Without these hooks, the script may fail or produce only the residual-stream analysis.

## Memory and Performance

- `N_INST = 256` prompts are used for each category;
- `BATCH_SIZE = 32` controls batch size;
- activations are moved to the CPU after each forward pass;
- large MoE models require substantial memory;
- with CUDA, the recent TransformerLens path uses `device_map="auto"`;
- without a GPU, the script uses `float32` and may be very slow.

Reduce `N_INST` or `BATCH_SIZE` in `refusal_viz.py` if you run out of memory.

## Dependencies

Dependencies are listed in [`requirements.txt`](requirements.txt):

- PyTorch;
- TransformerLens;
- Transformers;
- Datasets;
- tqdm;
- Matplotlib;
- Accelerate.

## Limitations

- The script analyzes the last token of each prompt;
- it assumes that left padding places the last real token at position `-1`;
- it does not generate model responses;
- it does not prove that a direction is causal;
- it measures statistical separation on the selected datasets;
- hook names vary across architectures and TransformerLens versions;
- results depend on the tokenizer, chat template, and loaded data.

## License

This repository does not currently define a license. Add a `LICENSE` file before public distribution.
