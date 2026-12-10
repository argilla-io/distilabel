# Create a named entity recognition dataset from maintenance records

This example labels equipment parts and facility names in short maintenance records using a local Ollama model. Replace the two sample records with your documents. To use different entity types, update the prompt and the allowed labels in `TAGS`.

With Ollama running, install the client and run the example from the repository root:

```bash
pip install "distilabel[ollama]"
ollama pull qwen2.5:3b
python examples/maintenance_ner.py
```

The dataset in `maintenance-ner/` retains the source text, tokens, model response and BIO tags. In the first record, `valve` is a `B-PART`. The two tokens in `North Yard` are `B-SITE` and `I-SITE`. The second record has one `O` per token. A null `ner_tags` flags a response for review when validation fails. Review the model's entity choices before training.

```python title="maintenance_ner.py"
--8<-- "examples/maintenance_ner.py"
```
