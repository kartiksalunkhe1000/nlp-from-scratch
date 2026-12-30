"""Day 6: Tiny Offline LCEL Chain Demo (Prompt | Model | StrOutputParser).

No API key or LangChain install needed! Just shows how the pipe (|) operator
connects steps cleanly — like Order Form -> Chef -> Waiter in a restaurant.
"""

from dataclasses import dataclass
from typing import Callable, Any


class Runnable:
    """Minimal runnable supporting the pipe (|) operator like LangChain LCEL."""

    def __init__(self, func: Callable[[Any], Any], name: str = "Step") -> None:
        self.func = func
        self.name = name

    def invoke(self, data: Any) -> Any:
        return self.func(data)

    def __or__(self, next_step: "Runnable") -> "Runnable":
        def combined(data: Any) -> Any:
            intermediate = self.invoke(data)
            return next_step.invoke(intermediate)

        return Runnable(combined, name=f"{self.name} | {next_step.name}")


@dataclass
class FakeAIMessage:
    """Mimics LangChain's AIMessage: holds both text content and metadata."""

    content: str
    model: str
    tokens_used: int


def make_prompt_template(system_msg: str) -> Runnable:
    def format_prompt(inputs: dict[str, str]) -> list[tuple[str, str]]:
        return [("system", system_msg), ("user", inputs["input"])]

    return Runnable(format_prompt, name="ChatPromptTemplate")


def make_fake_llm(model_name: str = "demo-llm") -> Runnable:
    knowledge = {
        "rag": "RAG is like an open-book exam: look up the right page first, then answer!",
        "lcel": "LCEL lets you snap Prompt | Model | Parser together like Lego bricks.",
    }

    def call_model(messages: list[tuple[str, str]]) -> FakeAIMessage:
        question = messages[-1][1].lower()
        reply = next(
            (ans for key, ans in knowledge.items() if key in question),
            "Great question! Connect a real LLM or Ollama model for a live answer.",
        )
        return FakeAIMessage(content=reply, model=model_name, tokens_used=len(question.split()) + len(reply.split()))

    return Runnable(call_model, name="ChatModel")


str_output_parser = Runnable(lambda msg: msg.content, name="StrOutputParser")


if __name__ == "__main__":
    prompt = make_prompt_template("You are a friendly AI tutor explaining things simply.")
    llm = make_fake_llm("gemma-demo")

    print("=== 1. Without Output Parser (returns AIMessage + metadata) ===")
    chain_raw = prompt | llm
    raw_out = chain_raw.invoke({"input": "Explain RAG in one line"})
    print(" ", raw_out)

    print("\n=== 2. With StrOutputParser (clean string only!) ===")
    chain_clean = prompt | llm | str_output_parser
    for q in ["Explain RAG in one line", "What is LCEL?", "Tell me a joke"]:
        print(f"  Q: {q}\n  A: {chain_clean.invoke({'input': q})}\n")
