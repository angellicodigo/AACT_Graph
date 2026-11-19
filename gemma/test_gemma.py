import os
import sys
from typing import Sequence
from dotenv import find_dotenv, load_dotenv
from vllm import LLM, SamplingParams


def resolve_model_path() -> str:
    load_dotenv(find_dotenv())
    modelPath = os.getenv("GEMMA_PATH")
    if not modelPath:
        raise ValueError("GEMMA_PATH environment variable not found in .env or system environment.")
    if not os.path.isdir(modelPath):
        raise FileNotFoundError(f"Model directory specified by GEMMA_PATH does not exist: {modelPath}")
    return modelPath


def generate_response(llm: LLM, promptText: str, samplingParams: SamplingParams) -> str:
    outputs = llm.generate([promptText], samplingParams)
    return outputs[0].outputs[0].text


def main() -> None:
    modelPath = resolve_model_path()
    print(f"Loading Gemma model from: {modelPath}")

    llm = LLM(
        model=modelPath,
        max_model_len=4096,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
    )

    samplingParams = SamplingParams(
        temperature=0.7,
        max_tokens=64,
    )

    prompt = "Hello! Who are you?"
    print(f"\nSending prompt: {prompt}")

    reply = generate_response(llm, prompt, samplingParams)
    print(f"\nResponse from Gemma:\n{reply}\n")


if __name__ == "__main__":
    main()
