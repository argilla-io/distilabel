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


import pytest

from distilabel.constants import DISTILABEL_METADATA_KEY
from distilabel.errors import DistilabelUserError
from distilabel.pipeline.local import Pipeline
from distilabel.steps import GroupColumns, LoadDataFromDicts
from distilabel.steps.tasks import TextGeneration


class TestGroupColumns:
    def test_init(self) -> None:
        task = GroupColumns(
            name="group-columns",
            columns=["a", "b"],
            pipeline=Pipeline(name="unit-test-pipeline"),
        )
        assert task.inputs == ["a", "b"]
        assert task.outputs == ["grouped_a", "grouped_b"]

        task = GroupColumns(
            name="group-columns",
            columns=["a", "b"],
            output_columns=["c", "d"],
            pipeline=Pipeline(name="unit-test-pipeline"),
        )
        assert task.inputs == ["a", "b"]
        assert task.outputs == ["c", "d"]

    def test_process(self) -> None:
        group = GroupColumns(
            name="group-columns",
            columns=["a", "b"],
            pipeline=Pipeline(name="unit-test-pipeline"),
        )
        output = next(
            group.process(
                [{"a": 1, "b": 2, DISTILABEL_METADATA_KEY: {"model": "model-1"}}],
                [{"a": 3, "b": 4, DISTILABEL_METADATA_KEY: {"model": "model-2"}}],
            )
        )
        assert output == [
            {
                "grouped_a": [1, 3],
                "grouped_b": [2, 4],
                DISTILABEL_METADATA_KEY: {"model": ["model-1", "model-2"]},
            }
        ]

    @pytest.mark.parametrize(
        "left_n,right_n,grouped", [(1, 3, False), (2, 2, False), (1, 3, True)]
    )
    def test_sibling_task_rows(self, dummy_llm, left_n, right_n, grouped) -> None:
        with Pipeline(name="group-siblings") as pipeline:
            source = LoadDataFromDicts(
                data=[{"instruction": "a"}, {"instruction": "b"}]
            )
            left = TextGeneration(
                llm=dummy_llm, num_generations=left_n, group_generations=grouped
            )
            right = TextGeneration(llm=dummy_llm, group_generations=grouped)
            group = GroupColumns(columns=["generation"], input_batch_size=1)
            source >> [left, right] >> group

        right.set_runtime_parameters({"num_generations": right_n})
        if not grouped and left_n != right_n:
            with pytest.raises(DistilabelUserError, match="group_generations=True"):
                pipeline.dag.validate()
        else:
            pipeline.dag.validate()

    def test_group_independent_sources(self, dummy_llm) -> None:
        with Pipeline(name="independent-sources") as pipeline:
            left = TextGeneration(llm=dummy_llm, num_generations=2)
            right = TextGeneration(llm=dummy_llm)
            LoadDataFromDicts(data=[{"instruction": "a"}]) >> left
            (
                LoadDataFromDicts(data=[{"instruction": "a"}, {"instruction": "b"}])
                >> right
            )
            [left, right] >> GroupColumns(columns=["generation"])

        pipeline.dag.validate()
