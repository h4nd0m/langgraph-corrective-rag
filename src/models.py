import gc
import torch
from langchain_huggingface import ChatHuggingFace, HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_LLM_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str | None = None,
    batch_size: int = 32,
) -> HuggingFaceEmbeddings:
    target_device = device or get_device()
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": target_device},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": batch_size,
        },
    )
    if target_device == "cuda":
        embeddings._client.half()
    return embeddings


def load_qwen_model(model_name: str = DEFAULT_LLM_MODEL):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model.generation_config.max_length = None
    model.eval()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, tokenizer


def build_chat_llm(
    model,
    tokenizer,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: float | None = None,
) -> ChatHuggingFace:
    pipe_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "return_full_text": False,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample and temperature is not None:
        pipe_kwargs["temperature"] = temperature
        pipe_kwargs["top_p"] = 0.9

    gen_pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        **pipe_kwargs,
    )
    hf_llm = HuggingFacePipeline(pipeline=gen_pipe)
    return ChatHuggingFace(llm=hf_llm, tokenizer=tokenizer)