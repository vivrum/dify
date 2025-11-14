
from core.model_runtime.model_providers.awesomellm.llm import AwesomeLLMProvider


def test_invoke_llm():
    provider = AwesomeLLMProvider(tenant_id="test", provider_name="awesomellm")
    result = provider.invoke_llm(
        prompt_messages=[],
        model_parameters={},
        stream=False,
    )
    assert result.message.content == "Hello from AwesomeLLM!"
