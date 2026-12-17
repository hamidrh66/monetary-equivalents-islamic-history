# Transaction Century Revision: Python package and notebook

This directory contains the implementation accompanying Section 2.3.3 of Hamid Reza Hakimi's dissertation. The [component README](../README.md) documents the input format, century-revision rules, output fields, examples, and audit reports. The [component citation](../CITATION.cff) supplies the preferred citation to the dissertation code repository.

## Installation and command-line use

Python 3.10 or later is required. From this `code/` directory, install the package and its runtime dependencies:

```bash
python -m pip install -e .
```

The runtime dependencies are `openai>=2.0,<3` and `tiktoken>=0.8,<1`. The historical package-version snapshot in `requirements-tested.txt` records the environment of an earlier local software check. Preserve the environment used for each new research run separately.

Prepare a local configuration using the component's template:

```bash
cp ../config/config.example.json ../config/config.json
```

Edit the input path, work root, run identifier, model settings, and pilot limit in that file. Relative paths resolve from the configuration file's directory. Then run the explicit stages:

```bash
python revise_years.py --config ../config/config.json build
python revise_years.py --config ../config/config.json estimate
```

After reviewing the requests and estimate, set `OPENAI_API_KEY` in the environment and submit:

```bash
python revise_years.py --config ../config/config.json submit --yes
python revise_years.py --config ../config/config.json refresh
python revise_years.py --config ../config/config.json merge
```

Submission sends the selected passages and headings to the API and incurs charges. Repeat `refresh` and `merge` as results become available. Build, estimate, and merge do not call the model. The first tokenizer use can download encoding data. The equivalent installed entry points are `century-revision` and `python -m century_revision`.

A merge exit status of `2` means that only a partial output is available. Consult the component README for completion rules, audit interpretation, and recovery after an interrupted submission.

## Notebook

Open `transaction_century_revision_colab.ipynb` in Google Colab or Jupyter and follow its cells in order. It embeds the same Python modules and can run without installing this source directory. Its initial artificial demonstration is retained as a software fixture. To use the corpus examples in `../examples/`, turn off `USE_SYNTHETIC_EXAMPLE` and set the input path in the notebook settings.

## Source synchronization and software checks

The notebook is generated from `src/century_revision/` and the artificial fixture in `tests/fixtures/`. From this directory:

```bash
python scripts/build_notebook.py
python scripts/build_notebook.py --check
python -m unittest discover -s tests -v
```

The existing tests use artificial inputs and a fake API; they do not submit model jobs or measure historical accuracy. The internal package version `1.0.0` and request-builder identifiers are implementation provenance. They do not assign a release number or DOI to the dissertation repository.

## License

This code uses the repository's MIT License. A copy is included in [LICENSE](LICENSE) for Python source distributions.
