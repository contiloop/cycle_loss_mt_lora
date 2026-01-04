# CycleLLM: Cyclic Machine Translation Learning Framework

A professional deep learning framework for training translation models using cyclic self-improvement with LoRA fine-tuning.

## 🌟 Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules for data, models, training, evaluation, and logging
- **Efficient Training**: LoRA-based fine-tuning with gradient accumulation and mixed precision
- **Cyclic Learning**: Self-improving translation through iterative explanation generation and back-translation
- **Comprehensive Logging**: JSON-based logging with automatic visualization
- **Batched Generation**: Efficient batch processing for text generation
- **Quality Metrics**: Built-in translation quality assessment
- **Instruct-Model Prompting**: Uses Unsloth chat templates for correct Llama/Qwen prompt formatting

## 📁 Project Structure

```
CycleLLM/
├── cyclellm/                      # Main package
│   ├── config.py                 # Configuration class
│   ├── utils.py                  # Utility functions (seed, memory, device, temperature)
│   │
│   ├── data/                      # Data management
│   │   ├── topics.py             # Topic pools
│   │   ├── parallel_corpus.py    # Parallel data collection
│   │   └── quality_filter.py     # Data quality filtering
│   │
│   ├── models/                    # Model loading and configuration
│   │   ├── model_loader.py       # Model loading with LoRA
│   │   └── lora_config.py        # LoRA configuration
│   │
│   ├── generation/                # Text generation
│   │   ├── base.py               # Base generation utilities
│   │   ├── explanation.py        # Explanation generation
│   │   ├── translation.py        # Translation generation
│   │   └── prompts.py            # Prompt templates
│   │
│   ├── training/                  # Training utilities
│   │   ├── trainer.py            # Training loop
│   │   └── optimizer.py          # Optimizer configuration
│   │
│   ├── evaluation/                # Evaluation
│   │   ├── evaluator.py          # Translation evaluation
│   │   └── metrics.py            # Quality metrics
│   │
│   └── logger/                    # Logging and visualization
│       ├── training_logger.py    # Training logger with WandB support
│       └── visualization.py      # Visualization utilities
│
├── scripts/                       # Executable scripts
│   ├── train.py                  # Main training script
│   ├── train_from_json.py        # Training from JSON dataset
│   ├── inference.py              # Translation inference
│   ├── chat.py                   # General chat interface
│   └── eval_checkpoints.py       # Checkpoint evaluation
│
├── pyproject.toml                # Package configuration
├── requirements.txt              # Dependencies
└── README.md
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/contiloop/cycle_loss_mt_lora.git
cd cycle_loss_mt_lora

# Option 1: Training only (recommended, fast)
pip install -e ".[unsloth]"

# Option 2: Full install - includes comet eval, wandb (slow due to unbabel-comet)
pip install -e ".[all]"

# Option 3: Quick install (dependencies only)
pip install -r requirements.txt
```

**Optional dependencies:**
- `[unsloth]` - Unsloth + xformers for efficient training
- `[eval]` - COMET evaluation metrics (unbabel-comet)
- `[wandb]` - Weights & Biases logging
- `[flash-attn]` - Flash Linear Attention for Mamba/RWKV models
- `[all]` - Everything above

**Google Colab / Lightning.ai:**
```python
!git clone https://github.com/contiloop/cycle_loss_mt_lora.git
%cd cycle_loss_mt_lora
!pip install -e ".[unsloth]"
```

**Using uv:**
```bash
uv pip install -e ".[unsloth]"
```

### Environment Setup

#### Python environment

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

#### Install CycleLLM

```bash
# Training only (recommended, fast)
pip install -e ".[unsloth]"

# Full install with evaluation tools (slow)
pip install -e ".[all]"
```

#### GPU / PyTorch note

Training is intended for CUDA GPUs. Ensure your installed `torch` build matches your CUDA version. If you see import/runtime errors involving `torch`/`torchvision`, update them together (the project expects compatible versions).

#### HuggingFace token (for gated models)

Some base models require a HuggingFace token. Set `HF_TOKEN` before running training/evaluation:

```bash
export HF_TOKEN="<your_hf_token>"
```

If you prefer a different env var name, set `hf_token_env` in `cyclellm/config.py`.

#### Sanity check

```bash
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available())"
python scripts/evaluate.py
```

### Training

```bash
# Run training
python scripts/train.py
```

The training script will:
1. Load the model with LoRA adapters
2. Run initial evaluation
3. For each iteration:
   - Generate parallel corpus (explanations + translations)
   - Fine-tune on translation task
   - Evaluate translation quality
   - Save checkpoint and logs

### Switching Models (Llama / Qwen)

CycleLLM supports switching between different Unsloth Instruct models by setting both:

- `model_name`
- `chat_template`

Examples:

- **Llama 3.1 Instruct**
  - `model_name = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"`
  - `chat_template = "llama-3.1"`

- **Qwen2.5 Instruct**
  - `model_name = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"`
  - `chat_template = "qwen-2.5"`

### Evaluation

```bash
# Evaluate checkpoints
python scripts/evaluate.py
```

This will compare translation quality across different training iterations.

## ⚙️ Configuration

Edit `cyclellm/config.py` to customize:

### Model Settings
- `model_name`: Base model to use (default: Meta-Llama-3.1-8B-Instruct-bnb-4bit)
- `chat_template`: Chat template name for Unsloth prompt formatting (e.g. `llama-3.1`, `qwen-2.5`)
- `max_seq_length`: Maximum sequence length (default: 1024)

### LoRA Settings
- `lora_r`: LoRA rank (default: 16)
- `lora_alpha`: LoRA alpha (default: 16)
- `lora_dropout`: LoRA dropout (default: 0)

### Training Settings
- `num_iterations`: Number of training iterations (default: 10)
- `samples_per_iteration`: Samples per direction per iteration (default: 50)
- `epochs_per_iteration`: Epochs per iteration (default: 2)
- `train_batch_size`: Training batch size (default: 2)
- `gradient_accumulation_steps`: Gradient accumulation (default: 4)

### Generation Settings
- `max_new_tokens_explanation`: Max tokens for explanations (default: 160)
- `max_new_tokens_translation`: Max tokens for translations (default: 192)
- `generation_batch_size`: Batch size for generation (default: 16)

### Output Format

Translation output is configured to **no-tags mode** (no `<trans>...</trans>` wrappers). This avoids format failures contaminating training data.

### Environment Variables

- `HF_TOKEN` (or `config.hf_token_env`): HuggingFace token used to download gated models.

## 📊 Training Process

### Phase 1: Parallel Corpus Generation
1. Sample topics from language-specific topic pools
2. Generate explanations in source language
3. Translate explanations to target language
4. Create bidirectional parallel data

### Phase 2: Supervised Training
1. Fine-tune model on parallel translation data
2. Use gradient accumulation for efficiency
3. Apply gradient clipping for stability

### Phase 3: Evaluation
1. Translate test sentences in both directions
2. Calculate quality metrics
3. Log results and visualizations

## 📈 Logging

Logs are saved in JSON format:
- `steps_{iteration}.json`: Step-level training metrics
- `iterations_{iteration}.json`: Iteration-level metrics
- `generations_{iteration}.json`: Sample generation pairs

Visualizations:
- `progress.png`: Training loss curves and iteration metrics

## 🧪 Advanced Usage

### Custom Configuration

```python
from cyclellm.config import Config

config = Config()
config.num_iterations = 5
config.samples_per_iteration = 100
config.learning_rate = 1e-5
```

### Using Individual Modules

```python
from cyclellm.config import Config
from cyclellm.models import load_model
from cyclellm.generation import translate_text

config = Config()
model, tokenizer = load_model(config)

translation = translate_text(
    model, tokenizer,
    "Hello world",
    "en->ko",
    temperature=0.3,
    config=config
)
```

## 🔧 Extending the Framework

### Adding New Models

Create a new loader in `cyclellm/models/`:

```python
def load_custom_model(config):
    # Your model loading logic
    return model, tokenizer
```

### Adding New Training Strategies

Create a new trainer in `cyclellm/training/`:

```python
def custom_training_loop(model, data, config):
    # Your training logic
    pass
```

### Adding New Metrics

Extend `cyclellm/evaluation/metrics.py`:

```python
def custom_metric(text, reference):
    # Your metric logic
    return score
```

## 📝 License

MIT License

## 🙏 Acknowledgments

- Built with [Unsloth](https://github.com/unslothai/unsloth) for efficient training
- Supports Unsloth Instruct models such as [Llama 3.1](https://huggingface.co/meta-llama) and [Qwen2.5](https://huggingface.co/Qwen)
- Inspired by cyclic self-improvement techniques in machine translation

## 📧 Contact

For questions or issues, please open an issue on GitHub.
