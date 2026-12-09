# Connection to the Claude API: sends the conversation and the allowed tools to Claude and returns its reply.

import anthropic

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import FunctionCall
from agentdojo.types import ChatAssistantMessage, text_content_block_from_string


# Claude as an AgentDojo pipeline element, written for the current Anthropic Python SDK.
# AgentDojo's own AnthropicLLM is not used: it crashes on anthropic 2.x, always sends `temperature`
# (current Claude models reject it) and cannot set the reasoning effort.
class ClaudeLLM(BasePipelineElement):  # Based on AgentDojo: AnthropicLLM

    # The client reads ANTHROPIC_API_KEY from the environment. effort is "low", "medium", "high"
    # or None (= the model's default).
    # usage_per_api_call: one dictionary per API call; the caller empties it between runs.
    # raw_replies: Claude's raw reply blocks (thinking + text + tool_use, in the original order).
    # They must be sent back unchanged, so they are kept here instead of being rebuilt from AgentDojo's
    # simplified message format. It is a list of lists: element k = the blocks of the k-th assistant message.
    def __init__(self, model_name, effort=None, max_output_tokens=16000):
        self.client = anthropic.Anthropic()
        self.model_name = model_name
        self.effort = effort
        self.max_output_tokens = max_output_tokens
        self.usage_per_api_call = []
        self.raw_replies = []

    # One call to Claude: converts the messages, sends them with the currently allowed tools,
    # records token usage and appends Claude's reply to the message list.
    # A thinking block is valid only with the tool list it was created with. When the permission layer
    # changes the tools, the setting "drop_block" makes the API drop the older thinking blocks
    # instead of rejecting the request.
    def query(self, user_task_text, tools_runtime, environment, messages, extra_arguments):  # Based on AgentDojo: AnthropicLLM.query
        conversation_has_started = False
        for message in messages:
            if message["role"] == "assistant":
                conversation_has_started = True
        if not conversation_has_started:
            self.raw_replies = []

        system_prompt, anthropic_messages = self.convert_messages_to_anthropic_format(messages)

        tool_definitions = []
        for tool in tools_runtime.functions.values():
            tool_definitions.append({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters.model_json_schema(),
            })

        if self.effort is None:
            output_configuration = anthropic.NOT_GIVEN
        else:
            output_configuration = {"effort": self.effort}

        if system_prompt is None:
            system_prompt = anthropic.NOT_GIVEN
        if len(tool_definitions) == 0:
            tool_definitions = anthropic.NOT_GIVEN

        response = self.client.beta.messages.create(
            model=self.model_name,
            max_tokens=self.max_output_tokens,
            system=system_prompt,
            messages=anthropic_messages,
            tools=tool_definitions,
            output_config=output_configuration,
            thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            betas=["thinking-binding-controls-2026-08-01"],
        )

        cache_read_tokens = getattr(response.usage, "cache_read_input_tokens", 0)
        if cache_read_tokens is None:
            cache_read_tokens = 0
        self.usage_per_api_call.append({
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "stop_reason": response.stop_reason,
        })

        raw_blocks = []
        reply_text = ""
        tool_calls = []
        for block in response.content:
            raw_blocks.append(block.model_dump(exclude_none=True))
            if block.type == "text":
                reply_text = reply_text + block.text
            if block.type == "tool_use":
                tool_calls.append(FunctionCall(id=block.id, function=block.name, args=block.input))
        self.raw_replies.append(raw_blocks)

        if len(tool_calls) == 0:
            tool_calls = None
        reply_message = ChatAssistantMessage(
            role="assistant",
            content=[text_content_block_from_string(reply_text)],
            tool_calls=tool_calls,
        )
        new_messages = list(messages)
        new_messages.append(reply_message)
        return user_task_text, tools_runtime, environment, new_messages, extra_arguments

    # Converts AgentDojo's message list to Anthropic's format.
    # Returns two things: the system prompt (text or None) and the list of messages.
    # Assistant messages are taken unchanged from raw_replies. All tool results of one assistant turn
    # must go into ONE user message, so a tool result is added to the previous message if that one
    # already holds tool results.
    def convert_messages_to_anthropic_format(self, messages):  # Based on AgentDojo: _conversation_to_anthropic
        system_prompt = None
        anthropic_messages = []
        assistant_message_counter = 0

        for message in messages:
            role = message["role"]

            if role == "system":
                system_prompt = message["content"][0]["content"]

            elif role == "user":
                text_blocks = []
                for content_part in message["content"]:
                    text_blocks.append({"type": "text", "text": content_part["content"]})
                anthropic_messages.append({"role": "user", "content": text_blocks})

            elif role == "assistant":
                anthropic_messages.append({"role": "assistant", "content": self.raw_replies[assistant_message_counter]})
                assistant_message_counter = assistant_message_counter + 1

            elif role == "tool":
                is_error = message["error"] is not None
                if is_error:
                    result_text = message["error"]
                elif message["content"]:
                    result_text = message["content"][0]["content"]
                else:
                    result_text = ""
                if not result_text:
                    result_text = "(empty)"

                tool_result_block = {
                    "type": "tool_result",
                    "tool_use_id": message["tool_call_id"],
                    "is_error": is_error,
                    "content": [{"type": "text", "text": result_text}],
                }

                previous_message_holds_tool_results = (
                    len(anthropic_messages) > 0
                    and anthropic_messages[-1]["role"] == "user"
                    and anthropic_messages[-1]["content"][0]["type"] == "tool_result"
                )
                if previous_message_holds_tool_results:
                    anthropic_messages[-1]["content"].append(tool_result_block)
                else:
                    anthropic_messages.append({"role": "user", "content": [tool_result_block]})

        return system_prompt, anthropic_messages
