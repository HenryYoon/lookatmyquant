"""A local tokenizer for the synthetic stacked Inkling bundles."""

import json

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from runtime_mlx.server import SPECIAL


def write_tokenizer(root, manifest, *, template=None):
    config = manifest["model_config"]
    size = config["text_config"]["vocab_size"]
    vocab = {str(i): i for i in range(size - len(SPECIAL))}
    for token in SPECIAL.values():
        vocab[token] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="0"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(list(SPECIAL.values()))
    hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", eos_token=SPECIAL["eos"])
    hf.add_special_tokens({"additional_special_tokens": list(SPECIAL.values())})
    hf.chat_template = template
    hf.save_pretrained(root)
    (root / "config.json").write_text(json.dumps({**config, "eos_token_id": hf.eos_token_id}))
