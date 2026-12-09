# Examples: Text-derived Chronological and Geographical Anchors

This directory contains selected examples from the corpus used in Section 2.3.1 of the dissertation. The examples demonstrate the input data structure and the corresponding enriched monetary records produced by the text-derived chronological and geographical anchoring procedure.

## Files

- `example_input.json`: Selected corpus passages (MIUs) and their monetary records before chronological and geographical enrichment.
- `example_expected_output.json`: The corresponding enriched records, including the assigned chronological and geographical anchors, evidence types, evidence quotations, and review flags.

## Usage

To test the procedure using these examples, set `INPUT_JSON` in the notebook to the example input file, choose a separate working directory and run identifier, and follow the instructions in the [main README](../README.md).

Running the procedure requires access to the OpenAI API and may incur API charges. Because large language model outputs are not necessarily deterministic, repeated executions may produce slightly different results.

## Purpose and Limitations

These examples illustrate the application of the methodology to actual Arabic historical and biographical texts. They are intended to facilitate understanding and reproducibility of the computational workflow.

The examples constitute a small subset of the research corpus and are not intended as a comprehensive evaluation benchmark.

## Sources and License

The example texts are selected from the research corpus assembled for the dissertation.
The original corpus identifiers are retained in the example files.

The MIT license of this repository applies to the software.
The source texts remain subject to their original licensing terms.
