from collections.abc import Generator

from core.model_runtime.entities.llm_entities import LLMResult, LLMResultChunk, LLMResultChunkDelta, LLMUsage
from core.model_runtime.entities.message_entities import AssistantPromptMessage, PromptMessage, PromptMessageTool
from core.model_runtime.model_providers.__base.large_language_model import LargeLanguageModel


class AwesomeLLMProvider(LargeLanguageModel):
    def invoke_llm(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        stop: list[str] | None = None,
        stream: bool = True,
        user: str | None = None,
        tools: list[PromptMessageTool] | None = None,
    ) -> LLMResult | Generator[LLMResultChunk, None, None]:
        # A mock implementation that returns a simple response
        if stream:
            yield LLMResultChunk(
                model=model,
                delta=LLMResultChunkDelta(
                    index=0,
                    message=AssistantPromptMessage(content="Hello from AwesomeLLM!"),
                )
            )
        else:
            usage = LLMUsage.empty_usage()
            usage.total_tokens = 5
            return LLMResult(
                model=model,
                message=AssistantPromptMessage(content="Hello from AwesomeLLM!"),
                usage=usage,
            )

    def get_num_tokens(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        tools: list[PromptMessageTool] | None = None,
    ) -> int:
        # A mock implementation that returns a fixed number of tokens
        return 5
