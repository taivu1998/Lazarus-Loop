import torch
from typing import Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

# Try to import Unsloth, fall back to standard transformers if not available
try:
    from unsloth import FastLanguageModel

    UNSLOTH_AVAILABLE = True
except ImportError:
    UNSLOTH_AVAILABLE = False
    logger.warning("Unsloth not available. Install with: pip install unsloth")
    logger.warning("Falling back to standard transformers (slower training).")


def add_special_token(model, tokenizer, special_token: str) -> None:
    """
    Adds a special token to the tokenizer and resizes model embeddings.
    Initializes new embeddings to match the mean of existing token embeddings
    for smoother convergence.
    """
    if special_token not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [special_token]})

        # Get the new token ID
        new_token_id = tokenizer.convert_tokens_to_ids(special_token)

        # Store old embeddings before resizing
        old_embeddings = model.get_input_embeddings().weight.data.clone()

        # Handle output embeddings if they exist (for models with separate input/output)
        has_output_embeddings = (
            hasattr(model, "get_output_embeddings")
            and model.get_output_embeddings() is not None
        )
        if has_output_embeddings:
            old_output_embeddings = model.get_output_embeddings().weight.data.clone()

        # Resize model embeddings to accommodate new token
        model.resize_token_embeddings(len(tokenizer))

        # Initialize new token embeddings to mean of existing embeddings
        new_embeddings = model.get_input_embeddings().weight.data
        mean_init = old_embeddings.mean(dim=0, keepdim=True)
        new_embeddings[new_token_id] = mean_init.squeeze()

        # Initialize output embeddings if they exist
        if has_output_embeddings:
            new_output_embeddings = model.get_output_embeddings().weight.data
            mean_output_init = old_output_embeddings.mean(dim=0, keepdim=True)
            new_output_embeddings[new_token_id] = mean_output_init.squeeze()

        logger.info(
            f"Added special token '{special_token}' (ID: {new_token_id}) with mean-initialized embeddings"
        )
    else:
        logger.info(f"Special token '{special_token}' already exists in tokenizer")


def ensure_pad_token_sync(tokenizer, model) -> None:
    """
    Ensure pad_token_id is consistent between tokenizer and model config.
    This is critical for the data collator to properly mask padding tokens.
    """
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.info("Set pad_token to eos_token")

    # Sync model config
    if hasattr(model, "config") and hasattr(model.config, "pad_token_id"):
        model.config.pad_token_id = tokenizer.pad_token_id

    # For PEFT models, also sync the base model config
    if hasattr(model, "base_model") and hasattr(model.base_model, "config"):
        if hasattr(model.base_model.config, "pad_token_id"):
            model.base_model.config.pad_token_id = tokenizer.pad_token_id

    logger.info(f"Synchronized pad_token_id: {tokenizer.pad_token_id}")


def validate_special_token(tokenizer, special_token: str) -> bool:
    """
    Validate that special token is properly in tokenizer vocabulary.
    Returns True if valid, False otherwise.
    """
    if special_token not in tokenizer.get_vocab():
        logger.error(
            f"Special token '{special_token}' NOT found in tokenizer vocabulary!"
        )
        available = [t for t in tokenizer.get_vocab().keys() if t.startswith("<|")][:10]
        logger.error(f"Available special tokens (sample): {available}")
        return False

    token_id = tokenizer.convert_tokens_to_ids(special_token)
    logger.info(f"Special token '{special_token}' validated: ID = {token_id}")
    return True


def validate_model_setup(tokenizer, model, special_token: str) -> bool:
    """
    Comprehensive validation of model and tokenizer setup.
    Returns True if all validations pass.
    """
    all_valid = True

    # Validate special token
    if not validate_special_token(tokenizer, special_token):
        all_valid = False

    # Validate pad token
    if tokenizer.pad_token_id is None:
        logger.error("pad_token_id is None!")
        all_valid = False
    else:
        logger.info(f"pad_token_id validated: {tokenizer.pad_token_id}")

    # Validate model has embeddings
    try:
        embeddings = model.get_input_embeddings()
        vocab_size = embeddings.weight.shape[0]
        tokenizer_vocab_size = len(tokenizer)
        if vocab_size != tokenizer_vocab_size:
            logger.error(
                f"Vocabulary size mismatch: model={vocab_size}, tokenizer={tokenizer_vocab_size}"
            )
            all_valid = False
        else:
            logger.info(f"Vocabulary size validated: {vocab_size}")
    except Exception as e:
        logger.error(f"Failed to validate embeddings: {e}")
        all_valid = False

    return all_valid


def load_model_and_tokenizer_unsloth(
    config: Dict[str, Any], inference_mode: bool = False
) -> Tuple[Any, Any]:
    """
    Loads model using Unsloth for faster training.
    """
    model_name = config["model"]["base_model"]
    max_seq_length = config["model"]["max_seq_length"]
    load_in_4bit = config["model"]["load_in_4bit"]

    print(f"Loading {model_name} with Unsloth (Inference Mode: {inference_mode})...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )

    # Ensure pad token is set (required for batched training)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Add our special trigger token to the tokenizer
    special_token = config["training"].get("special_token", "<|wait|>")
    add_special_token(model, tokenizer, special_token)

    # Ensure pad_token_id is synchronized between tokenizer and model
    ensure_pad_token_sync(tokenizer, model)

    if not inference_mode:
        # Attach LoRA adapters for SFT
        model = FastLanguageModel.get_peft_model(
            model,
            r=config["lora"]["r"],
            target_modules=config["lora"]["target_modules"],
            lora_alpha=config["lora"]["lora_alpha"],
            lora_dropout=config["lora"]["lora_dropout"],
            bias=config["lora"]["bias"],
            use_gradient_checkpointing="unsloth",
            random_state=config["project"]["seed"],
        )
    else:
        FastLanguageModel.for_inference(model)

    return model, tokenizer


def load_model_and_tokenizer_transformers(
    config: Dict[str, Any], inference_mode: bool = False
) -> Tuple[Any, Any]:
    """
    Fallback: Loads model using standard transformers + PEFT.
    Slower but works without Unsloth.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import get_peft_model, LoraConfig, TaskType

    model_name = config["model"]["base_model"]
    load_in_4bit = config["model"]["load_in_4bit"]

    print(
        f"Loading {model_name} with transformers (Inference Mode: {inference_mode})..."
    )

    # Configure quantization if requested and bitsandbytes is available
    quantization_config = None
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            logger.info("Using 4-bit quantization with bitsandbytes")
        except ImportError:
            logger.warning(
                "bitsandbytes not available. Loading model without quantization."
            )
            logger.warning(
                "Install bitsandbytes for 4-bit quantization: pip install bitsandbytes"
            )
            load_in_4bit = False

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    # Add our special trigger token to the tokenizer
    special_token = config["training"].get("special_token", "<|wait|>")
    add_special_token(model, tokenizer, special_token)

    # Ensure pad_token_id is synchronized between tokenizer and model
    ensure_pad_token_sync(tokenizer, model)

    if not inference_mode:
        # Configure LoRA
        lora_config = LoraConfig(
            r=config["lora"]["r"],
            lora_alpha=config["lora"]["lora_alpha"],
            lora_dropout=config["lora"]["lora_dropout"],
            bias=config["lora"]["bias"],
            target_modules=config["lora"]["target_modules"],
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        # Enable gradient checkpointing to save memory (matches Unsloth behavior)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            logger.info("Enabled gradient checkpointing for memory efficiency")

    return model, tokenizer


def load_model_and_tokenizer(
    config: Dict[str, Any], inference_mode: bool = False
) -> Tuple[Any, Any]:
    """
    Loads model and tokenizer for training or inference.

    Uses Unsloth if available (2x faster training, 60% less VRAM).
    Falls back to standard transformers + PEFT if Unsloth is not installed.
    """
    if UNSLOTH_AVAILABLE:
        return load_model_and_tokenizer_unsloth(config, inference_mode)
    else:
        return load_model_and_tokenizer_transformers(config, inference_mode)
