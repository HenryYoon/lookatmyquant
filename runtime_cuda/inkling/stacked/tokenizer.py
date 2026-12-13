"""Text chat formatting for stacked exports missing their tokenizer template."""

# Exporters may ship only the tokenizer vocabulary and response parser. Use the
# Inkling message frames in that case, keeping any bundle-provided template intact.
_TEXT_CHAT = """\
{%- set levels = {'none': 0, 'off': 0, 'minimal': 0.1, 'low': 0.3, 'medium': 0.6, 'high': 0.9, 'xhigh': 0.95, 'max': 0.99} -%}
{%- set effort = reasoning_effort | default('medium') -%}
{%- for message in messages if message.role == 'system' -%}
<|message_system|><|content_text|>{{ message.content }}<|end_message|>
{%- endfor -%}
<|message_system|><|content_text|>Thinking effort level: {{ levels.get(effort, effort) }}<|end_message|>
{%- if tools -%}
<|message_system|><|content_text|>{{ tools | tojson }}<|end_message|>
{%- endif -%}
{%- for message in messages if message.role != 'system' -%}
{%- set role = 'model' if message.role == 'assistant' else message.role -%}
{%- if message.content or not message.tool_calls -%}
<|message_{{ role }}|><|content_text|>{{ message.content or '' }}<|end_message|>
{%- endif -%}
{%- for call in message.tool_calls | default([]) -%}
<|message_model|>{{ call.function.name }}<|content_invoke_tool_json|>
{{- call.function.arguments if call.function.arguments is string else call.function.arguments | tojson }}<|end_message|>
{%- endfor -%}
{%- if role == 'model' -%}<|content_model_end_sampling|>{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|message_model|>{%- endif -%}
"""


def ensure_chat_template(hf):
    if not getattr(hf, "chat_template", None):
        hf.chat_template = _TEXT_CHAT
