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

import importlib
import multiprocessing as mp
import os
import tempfile
from pathlib import Path
from typing import Any, Generator, Union

import fsspec
import pytest
from datasets import Dataset, IterableDataset
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.local import LocalFileSystem

from distilabel.distiset import Distiset
from distilabel.pipeline import Pipeline, local
from distilabel.steps.generators.huggingface import (
    LoadDataFromDisk,
    LoadDataFromFileSystem,
    LoadDataFromHub,
)
from tests.unit.pipeline.utils import DummyStep1

DISTILABEL_RUN_SLOW_TESTS = os.getenv("DISTILABEL_RUN_SLOW_TESTS", False)


class _ForkUnsafeTestFS(AsyncFileSystem):
    protocol = "testasync"
    _parent_pid: Union[int, None] = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if _ForkUnsafeTestFS._parent_pid is None:
            _ForkUnsafeTestFS._parent_pid = os.getpid()
        elif _ForkUnsafeTestFS._parent_pid != os.getpid():
            raise RuntimeError(
                "AsyncFileSystem initialized in parent process before fork!"
            )
        self._local = LocalFileSystem()

    @classmethod
    def _strip_protocol(cls, path: Any) -> Any:
        if isinstance(path, list):
            return [cls._strip_protocol(p) for p in path]
        return path.replace("testasync://", "")

    async def _info(self, path: str, **kwargs: Any) -> Any:
        return self._local.info(self._strip_protocol(path), **kwargs)

    async def _ls(self, path: str, detail: bool = True, **kwargs: Any) -> Any:
        return self._local.ls(self._strip_protocol(path), detail=detail, **kwargs)

    def _open(self, path: str, mode: str = "rb", **kwargs: Any) -> Any:
        return self._local._open(self._strip_protocol(path), mode=mode, **kwargs)

    async def _cat_file(
        self,
        path: str,
        start: Union[int, None] = None,
        end: Union[int, None] = None,
        **kwargs: Any,
    ) -> Any:
        return self._local.cat_file(
            self._strip_protocol(path), start=start, end=end, **kwargs
        )

    async def _get_file(self, rpath: str, lpath: str, **kwargs: Any) -> Any:
        return self._local.get_file(self._strip_protocol(rpath), lpath, **kwargs)


@pytest.fixture(scope="module")
def dataset_loader() -> Generator[Union[Dataset, IterableDataset], None, None]:
    load_hub_dataset = LoadDataFromHub(
        name="load_dataset",
        repo_id="distilabel-internal-testing/instruction-dataset-mini",
        split="test",
        batch_size=2,
        pipeline=Pipeline(name="dataset-pipeline"),
    )
    yield load_hub_dataset


@pytest.mark.skipif(
    not DISTILABEL_RUN_SLOW_TESTS,
    reason="These tests depend on internet connection, are slow and depend mainly on HF API, we don't need to test them often.",
)
class TestLoadDataFromHub:
    @pytest.mark.parametrize(
        "streaming, ds_type", [(True, IterableDataset), (False, Dataset)]
    )
    def test_runtime_parameters(self, streaming: bool, ds_type) -> None:
        load_hub_dataset = LoadDataFromHub(
            name="load_dataset",
            repo_id="distilabel-internal-testing/instruction-dataset-mini",
            split="test",
            streaming=streaming,
            batch_size=2,
            pipeline=Pipeline(name="dataset-pipeline"),
        )
        load_hub_dataset.load()
        assert isinstance(load_hub_dataset._dataset, ds_type)

        generator_step_output = next(load_hub_dataset.process())
        assert isinstance(generator_step_output, tuple)
        assert isinstance(generator_step_output[1], bool)
        assert len(generator_step_output[0]) == 2

    def test_dataset_outputs(self, dataset_loader: LoadDataFromHub) -> None:
        # TODO: This test can be run with/without internet connection, we should emulate it here with a mock.
        assert dataset_loader.outputs == ["prompt", "completion", "meta"]


class TestLoadDataFromFileSystem:
    @pytest.mark.parametrize("filetype", ["json", None])
    @pytest.mark.parametrize("streaming", [True, False])
    def test_read_from_jsonl(self, streaming: bool, filetype: Union[str, None]) -> None:
        loader = LoadDataFromFileSystem(
            filetype=filetype,
            data_files=str(Path(__file__).parent / "sample_functions.jsonl"),
            streaming=streaming,
        )
        loader.load()
        generator_step_output = next(loader.process())
        assert isinstance(generator_step_output, tuple)
        assert isinstance(generator_step_output[1], bool)
        assert len(generator_step_output[0]) == 11

    @pytest.mark.parametrize("filetype", ["json", None])
    def test_read_from_jsonl_with_folder(self, filetype: Union[str, None]) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            filename = "sample_functions.jsonl"
            sample_file = Path(__file__).parent / filename
            for i in range(3):
                Path(tmpdir).mkdir(parents=True, exist_ok=True)
                (Path(tmpdir) / f"sample_functions_{i}.jsonl").write_text(
                    sample_file.read_text(), encoding="utf-8"
                )

            loader = LoadDataFromFileSystem(
                filetype=filetype,
                data_files=str(Path(tmpdir) / "*.jsonl"),
            )
            loader.load()
            generator_step_output = next(loader.process())
            assert isinstance(generator_step_output, tuple)
            assert isinstance(generator_step_output[1], bool)
            assert len(generator_step_output[0]) == 33

    @pytest.mark.parametrize("filetype", ["json", None])
    def test_read_from_jsonl_with_nested_folder(
        self, filetype: Union[str, None]
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = "sample_functions.jsonl"
            sample_file = Path(__file__).parent / filename
            for folder in ["train", "validation"]:
                (Path(tmpdir) / folder).mkdir(parents=True, exist_ok=True)
                (Path(tmpdir) / folder / filename).write_text(
                    sample_file.read_text(), encoding="utf-8"
                )

            loader = LoadDataFromFileSystem(
                filetype=filetype,
                data_files=str(Path(tmpdir) / "**/*.jsonl"),
            )
            loader.load()
            generator_step_output = next(loader.process())
            assert isinstance(generator_step_output, tuple)
            assert isinstance(generator_step_output[1], bool)
            assert len(generator_step_output[0]) == 22

    def test_outputs(self) -> None:
        loader = LoadDataFromFileSystem(
            filetype="json",
            data_files=str(Path(__file__).parent / "sample_functions.jsonl"),
        )
        loader.load()
        assert loader.outputs == ["type", "function"]

    def test_loading_in_pipeline(self):
        with Pipeline():
            loader = LoadDataFromFileSystem(
                filetype="json",
                data_files=str(Path(__file__).parent / "sample_functions.jsonl"),
            )
            dummy = DummyStep1(input_mappings={"instruction": "function"})
            loader >> dummy
        assert loader.outputs == ["type", "function"]

    def test_outputs_does_not_populate_dataset(self) -> None:
        loader = LoadDataFromFileSystem(
            filetype="json",
            data_files=str(Path(__file__).parent / "sample_functions.jsonl"),
        )
        assert loader.outputs == ["type", "function"]
        assert loader._dataset is None

    def test_streaming_in_pipeline_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import datasets

        monkeypatch.setattr(datasets.config, "HF_UPDATE_DOWNLOAD_COUNTS", False)
        with tempfile.TemporaryDirectory() as tmpdir:
            with Pipeline(name="test-streaming-fs", cache_dir=tmpdir) as pipeline:
                LoadDataFromFileSystem(
                    filetype="json",
                    data_files=str(Path(__file__).parent / "sample_functions.jsonl"),
                    batch_size=2,
                    num_examples=2,
                    streaming=True,
                    output_mappings={"type": "seed"},
                )

            distiset = pipeline.run(use_cache=False)

        assert len(distiset["default"]["train"]) == 2
        assert "seed" in distiset["default"]["train"].column_names

    @pytest.mark.skipif(
        "fork" not in mp.get_all_start_methods(),
        reason="Test specifically verifies fork-safety with fsspec AsyncFileSystem.",
    )
    def test_fsspec_async_filesystem_in_fork_pipeline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import datasets

        monkeypatch.setattr(datasets.config, "HF_UPDATE_DOWNLOAD_COUNTS", False)
        _ForkUnsafeTestFS._parent_pid = None

        fork_ctx = mp.get_context("fork")

        class _ForkNoDaemonProcess(fork_ctx.Process):  # type: ignore[name-defined]
            @property
            def daemon(self) -> bool:
                return False

            @daemon.setter
            def daemon(self, value: bool) -> None:
                pass

        class _ForkNoDaemonContext(type(fork_ctx)):  # type: ignore[misc]
            Process = _ForkNoDaemonProcess

        orig_get_context = mp.get_context
        monkeypatch.setattr(
            mp,
            "get_context",
            lambda method=None: orig_get_context(method or "fork"),
        )
        monkeypatch.setattr(local, "_NoDaemonContext", _ForkNoDaemonContext)

        fsspec.register_implementation("testasync", _ForkUnsafeTestFS, clobber=True)
        try:
            sample = Path(__file__).parent.resolve() / "sample_functions.jsonl"
            with tempfile.TemporaryDirectory() as tmpdir:
                with Pipeline(name="test-fsspec-fork", cache_dir=tmpdir) as pipeline:
                    LoadDataFromFileSystem(
                        data_files=f"testasync://{sample}",
                        num_examples=2,
                        output_mappings={"type": "seed"},
                    )

                distiset = pipeline.run(use_cache=False)
        finally:
            importlib.import_module("fsspec.registry")._registry.pop("testasync", None)

        assert _ForkUnsafeTestFS._parent_pid is None
        assert len(distiset["default"]["train"]) == 2
        assert "seed" in distiset["default"]["train"].column_names


class TestLoadDataFromDisk:
    def test_load_dataset_from_disk(self) -> None:
        dataset = Dataset.from_dict({"a": [1, 2, 3]})
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = str(Path(tmpdir) / "dataset_path")
            dataset.save_to_disk(dataset_path)

            loader = LoadDataFromDisk(dataset_path=dataset_path)
            loader.load()
            generator_step_output = next(loader.process())
            assert isinstance(generator_step_output, tuple)
            assert isinstance(generator_step_output[1], bool)
            assert len(generator_step_output[0]) == 3

    @pytest.mark.parametrize("config_name", ["default", "missnamed_config"])
    def test_load_distiset_from_disk_default(self, config_name: str) -> None:
        distiset = Distiset(
            {
                "default": Dataset.from_dict({"a": [1, 2, 3]}),
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = str(Path(tmpdir) / "dataset_path")
            distiset.save_to_disk(dataset_path)

            loader = LoadDataFromDisk(
                dataset_path=dataset_path,
                is_distiset=True,
                config=config_name,
            )
            if config_name != "default":
                with pytest.raises(ValueError):
                    loader.load()
            else:
                loader.load()
                generator_step_output = next(loader.process())
                assert isinstance(generator_step_output, tuple)
                assert isinstance(generator_step_output[1], bool)
                assert len(generator_step_output[0]) == 3

    def test_load_distiset_from_disk(self) -> None:
        distiset = Distiset(
            {
                "leaf_step_1": Dataset.from_dict({"a": [1, 2, 3]}),
                "leaf_step_2": Dataset.from_dict(
                    {"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]}
                ),
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = str(Path(tmpdir) / "dataset_path")
            distiset.save_to_disk(dataset_path)

            loader = LoadDataFromDisk(
                dataset_path=dataset_path, is_distiset=True, config="leaf_step_1"
            )
            loader.load()
            generator_step_output = next(loader.process())
            assert isinstance(generator_step_output, tuple)
            assert isinstance(generator_step_output[1], bool)
            assert len(generator_step_output[0]) == 3
