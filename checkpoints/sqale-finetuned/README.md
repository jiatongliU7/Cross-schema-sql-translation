# SQaLe fine-tuned SBERT checkpoint

This is the checkpoint used for the project's unified test evaluation. It starts from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and was fine-tuned for question-to-reference-table retrieval. The training metadata records 161,317 verbose training questions, one epoch, and a same-schema negative per training example. See [training metadata](training_metadata.json) and the project [README](../../README.md) for the experimental context and limitations. `BASE_MODEL_CARD.md` is the model card saved with the checkpoint and describes the upstream base model; it is not a performance claim about this fine-tuned checkpoint.

The SHA-256 of `model.safetensors` is `ccd1e940420e621b26de3858345fffe1a7053309a9ab34417a5be27dc6e75d4a`, matching the recorded unified evaluation metadata. Model weights and tokenizer files are included. The recorded model card identifies the upstream base model license as Apache-2.0; consult the upstream model card and license for attribution and terms.

For inference with `sentence-transformers`:

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('checkpoints/sqale-finetuned')
embeddings = model.encode(['Which tables contain prescriptions?'], normalize_embeddings=True)
```

For the four-method evaluation, see the [unified experiment](../../experiments/sqale-training/unified/README.md). The source data and complete multi-shard training preparation are not included, so publishing this checkpoint does not by itself make the full training run reproducible.
