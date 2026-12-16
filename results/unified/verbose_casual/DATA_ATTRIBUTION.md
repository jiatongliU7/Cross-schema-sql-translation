# Dataset attribution and license

The original questions, reference SQL and schema identifiers in this study come from SQaLe-2. The team published the underlying predictions and schemas in [its unified run](https://github.com/jiatongliU7/schema-linking-robustness/blob/ea04afc1bc2c22ff34d9bbc73cc2ba4db71d976f/results/unified/metadata.json). The new material includes controlled English edits and analysis of those edits. The reference SQL stays unchanged for diagnostic comparisons. Some edits can change the meaning. The source revision and benchmark limitations are described in the [experiment notes](../../../experiments/sqale-training/unified/verbose_casual/README.md).

The following source notice accompanies the original data.

The question text in `predictions.jsonl.gz` and `review_sample.csv` is derived from [TRL Lab's SQaLe-2 text-to-SQL Queries](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries). Table and column names in `schema_snapshot.json.gz` are derived from [TRL Lab's SQaLe-2 text-to-SQL Schemas](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Schemas). Both dataset cards identify the license as MIT; consult the upstream cards for citation and provenance. The original dataset revision was not pinned. The data here are filtered/transformed research outputs, not the complete source datasets.

MIT License terms:

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

