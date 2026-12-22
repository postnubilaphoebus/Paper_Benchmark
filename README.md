# Q15 measurement-extraction benchmark

Twenty ME/CFS / Long COVID papers, their designated **ground-truth reference answers** (2,665 findings), and a **DeepSeek Flash result snapshot** (2,113 findings). Each result file describes exactly one paper. The references are our current best answers and remain open to scientific correction.

> **Scoring is experimental and currently unsuitable for model rankings.** The current matcher aligned only 8 pairs in this snapshot. Equivalent wording and missing optional context can prevent alignment and inflate false positives/negatives. These F1 scores do **not** establish poor DeepSeek performance. `match.py` is retained for development; it is not part of extraction.

## Files

```text
papers/                 20 UTF-8 article texts, including PDF-extracted text
reference/              20 best-reference JSONs: pmid_<PMID>.json
deepseek_results/       20 DeepSeek snapshot JSONs with the same filenames
manifest.json           IDs, source versions, hashes, counts and run-gap metadata
schema.json             Shared q15.simple.v2 output contract
INSTRUCTIONS.md         Extraction and statistical-selection rules
example.json            Synthetic formatting example used in model prompts
deepseek.py             API runner and CLI
batches.py              Bounded extraction, checkpoints and accepted-result assembly
source_text.py          Layout cleanup with mappings to original text
validate.py             Local structure, field-role and quotation checks
match.py                Experimental scorer; requirements-matching.txt is optional
tests/                  Offline regression tests
runs/                   New runs and checkpoints; created on demand, Git-ignored
```

The snapshots contain result JSONs only. Start new runs in `runs/`; the bundled snapshots cannot be resumed without their original journals. Twelve DeepSeek papers finished with rejected batches; their exported rows passed mechanical checks, but missing findings remain possible. Per-paper status is preserved in `manifest.json`.

## Run DeepSeek

Use **Python 3.10+ on Linux, macOS or WSL**. Extraction and validation need only the Python standard library. Run commands from this repository's root.

```bash
cd q15-measurement-benchmark

# Free: inspect a two-paper plan, without a key or network request.
python3 deepseek.py --limit 2 --dry-run

# Bash: read the key without storing it in shell history.
read -r -s -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY

# Paid: test two papers; output defaults to runs/deepseek.
python3 deepseek.py --limit 2

# Paid: continue across all 20, preserving completed batches.
python3 deepseek.py --resume
```

An already exported `DEEPSEEK_API_KEY` works directly. Options: `--paper 42484498` selects a PMID; `--output-dir runs/another_model` starts a separate run; `--model` overrides `deepseek-flash`.

Defaults: 8,192 output tokens, about 6,000 assigned source characters per batch, two split levels and **64 calls per paper across resumes** (not a dollar cap). Each batch receives full-paper context. Truncated/malformed responses split into smaller batches; invalid records are excluded without an endless repair loop.

Interrupted requests remain uncertain. Explicitly resend them with `--resume --retry-uncertain`; they may already have incurred a charge. Use `--resume --retry-failed` for known HTTP failures. Changing code, source, schema, model or settings requires a fresh output directory.

Each new paper run saves `pmid_ID.json` (accepted findings), `.report.json` (checks/gaps) and `.journal.json` (raw responses, usage and resumable state). Do not commit keys or new run journals.

## Output structure and purpose

```mermaid
flowchart TD
    P["One paper text + source-version note"] --> B["DeepSeek: bounded source batches"]
    B --> V["Local schema, quotation and source-range checks"]
    V --> J["pmid_ID.json: one assembled result per paper"]
    V --> A["Report + journal: rejected rows and checkpoints"]
    J --> M["measurements[]: one observation per marker / context / comparison"]
    M --> I["Identity: marker, property, compartment, readout"]
    M --> C["Context: group, comparator; specimen, cells, assay, time"]
    M --> F["Finding: direction, result; separate p / adjusted p / q"]
    M --> E["Evidence: verbatim excerpts + source location"]
```

Separate identity from its measurement: calcium is the marker; influx amplitude is its property; mitochondria is the compartment; fluorescence Fmax/F0 is the readout. A dye belongs in the assay, and relative fluorescence is not a calibrated calcium concentration. Separate comparisons prevent opposite results in different cells or conditions being merged.

Nine keys are required: `marker`, `property`, `compartment`, `readout`, `group`, `comparator`, `direction`, `result`, `evidence`. Use `null` where allowed and unsupported. Optional fields retain experimental details and statistics. See `schema.json` for types and direction labels.

For example, one observation from [PMID 42484498](papers/15_42484498.txt) looks like this. This excerpt is **not the full paper extraction**; see the [34-finding reference](reference/pmid_42484498.json) and [DeepSeek output](deepseek_results/pmid_42484498.json).

```json
{
  "schema_version": "q15.simple.v2",
  "paper_id": "pmid:42484498",
  "measurements": [
    {
      "marker": "Ca2+",
      "property": "influx amplitude",
      "compartment": "mitochondria",
      "readout": "relative fluorescence intensity (Fmax/F0)",
      "group": "PCC patients",
      "comparator": "healthy controls",
      "direction": "higher",
      "result": "Following depletion of internal Ca2+ stores and addition of 1.8 mM Ca2+, mitochondrial Ca2+ influx amplitude was higher in PCC (Mdn = 2.30, 1.76–2.83) than in HC (Mdn = 1.77, 1.42–2.49).",
      "evidence": [
        "Following depletion of internal Ca2+ stores, addition of 1.8 mM Ca2+ buffer resulted in a significantly faster rate of response (Figure 3b, slope, p < 0.0001) and higher mitochondrial Ca2+ influx amplitude (Figure 3c, p < 0.0001 in PCC (Mdn = 2.30, 1.76–2.83) compared with HC (Mdn = 1.77, 1.42–2.49)."
      ],
      "specimen": "freshly isolated NK cells",
      "cell_population": "NK cells",
      "assay": "live-cell fluorescence imaging with Rhod-2 AM and MitoTracker Green FM",
      "conditions": "1 µM thapsigargin pre-depletion of internal Ca2+ stores, followed by addition of 1.8 mM Ca2+ buffer",
      "nominal_p": "< 0.0001",
      "location": "Results 3.3 and Figure 3 caption"
    }
  ]
}
```

Targeted assays retain null results. Large omics panels prioritize the paper's significance criteria and borderline findings; otherwise the fallback borderline interval is 0.05 ≤ p/q < 0.10. Nominal and adjusted statistics stay separate. See `INSTRUCTIONS.md` for the full selection policy.

## Checks and limitations

```bash
python3 validate.py deepseek_results/pmid_42484498.json
python3 -m unittest discover -s tests -v
```

Validation is free and uses no API key. It checks structure, supplied-source hashes, quotation presence and a few field-role errors. It does **not** establish completeness, causal support, table interpretation or scientific correctness. Numerical matching tests skip if NumPy/SciPy are absent.

The parked scorer additionally needs `requirements-matching.txt` and CPU PyTorch. Its known issues include overly strict wording/context alignment, exact direction labels, free-text number comparisons and missing-field penalties. It rejected equivalent calcium results for paraphrased conditions, and microbiome results for singular/plural specimen wording. Calibrate it on manually adjudicated pairs before interpreting F1.

Use the supplied text version as benchmark scope: some files are preprints, one retains scanned-OCR uncertainty, and figure graphics/external supplements are not included. `manifest.json` preserves the details, source URLs and DOI attribution. Its archive-member entries describe original acquisition artifacts, not bundled files. Paper texts retain their original source terms; this repository does not relicense them.
