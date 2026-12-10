# Copyright 2023-present, Argilla, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import re

from datasets import Dataset

from distilabel.models import OllamaLLM
from distilabel.pipeline import Pipeline
from distilabel.steps.tasks import TextGeneration

TAGS = ("O", "B-PART", "I-PART", "B-SITE", "I-SITE")


def align_tags(row):
    """Keep labels only when every source token has one valid BIO tag."""
    try:
        labels = json.loads(row["generation"])["labels"]
    except (KeyError, TypeError, json.JSONDecodeError):
        return {"ner_tags": None}
    if not isinstance(labels, list) or len(labels) != len(row["tokens"]):
        return {"ner_tags": None}
    tags = []
    for token, label in zip(row["tokens"], labels):
        if not isinstance(label, list) or len(label) != 2 or label[0] != token:
            return {"ner_tags": None}
        tag = label[1]
        if tag not in TAGS:
            return {"ner_tags": None}
        previous = tags[-1] if tags else "O"
        if tag.startswith("I-") and previous not in (tag, "B-" + tag[2:]):
            return {"ner_tags": None}
        tags.append(tag)
    return {"ner_tags": tags}


if __name__ == "__main__":
    documents = Dataset.from_dict(
        {"text": ["Inspect the valve at North Yard.", "No faults found."]}
    )
    documents = documents.map(
        lambda row: {"tokens": re.findall(r"\w+|[^\w\s]", row["text"])}
    )

    with Pipeline(name="maintenance-ner") as pipeline:
        TextGeneration(
            llm=OllamaLLM(
                model="qwen2.5:3b",
                generation_kwargs={"format": "json", "options": {"temperature": 0}},
            ),
            columns=["tokens"],
            template="""Tag the tokens in a maintenance record. PART means a physical machine component.
SITE means a named facility. Use O for all other words and punctuation. B- begins an
entity and I- continues it. Return one [token, tag] pair for each input token, in order.

Input: ["Check", "the", "brake", "pad", "at", "West", "Depot", "."]
Output: {"labels": [["Check", "O"], ["the", "O"], ["brake", "B-PART"], ["pad", "I-PART"], ["at", "O"], ["West", "B-SITE"], ["Depot", "I-SITE"], [".", "O"]]}

Input: ["All", "checks", "passed", "."]
Output: {"labels": [["All", "O"], ["checks", "O"], ["passed", "O"], [".", "O"]]}

Input: {{ tokens }}
Output:""",
        )

    distiset = pipeline.run(dataset=documents)
    annotated = distiset["default"]["train"].map(align_tags)
    annotated.save_to_disk("maintenance-ner")
