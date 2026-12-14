import pytest
from jinja2.exceptions import SecurityError, TemplateError
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from llmengine.chat import render_chat

CHATML = (
    "{% for message in messages %}"
    "{% if loop.first and messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\nYou are a helpful assistant<|im_end|>\n' }}{% endif %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)

CONVERSATIONS = [
    [{"role": "user", "content": "hi"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
    [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c\nwith newline"},
    ],
]


@pytest.mark.parametrize("gen", [True, False])
@pytest.mark.parametrize("msgs", CONVERSATIONS)
def test_matches_transformers(msgs, gen):
    ref = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.BPE()), chat_template=CHATML)
    want = ref.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)
    assert render_chat(CHATML, msgs, add_generation_prompt=gen) == want


def test_raise_exception_surfaces():
    with pytest.raises(TemplateError, match="bad role"):
        render_chat("{{ raise_exception('bad role') }}", [])


def test_sandbox_blocks_attribute_tricks():
    with pytest.raises(SecurityError):
        render_chat("{{ ''.__class__.__mro__[1].__subclasses__() }}", [])
