# Q15: extract measurements from one paper

Read the supplied paper and extract its original biological measurements. Return one JSON object matching `schema.json`: `schema_version` is `q15.simple.v2`, `paper_id` is the supplied PMID identifier, and `measurements` is a list of flat records. The same format is used independently for every paper. Do not combine papers in a response.

Each record requires `marker`, `property`, `compartment`, `readout`, `group`, `comparator`, `direction`, `result`, and `evidence`. Include `compartment` and `readout` even when null. Use null for unreported details or a compartment that is not applicable; do not guess. Add optional details when available. Omitted optional fields mean unspecified, not normal or absent. The example is entirely invented and illustrates formatting only.

## Keep biological identity separate from measurement technique

- `marker`: the biological entity assessed, using the paper's name. Examples: Ca2+, CD38, a lipid, or a cell population. An indicator dye, detection antibody or assay is not the biological target it measures. Do not replace a measured endpoint with a proposed upstream mechanism.
- `property`: the biological attribute assessed, such as concentration, influx amplitude, RNA abundance, frequency or activity. Preserve denominators and gates where relevant. Activity, abundance and gene expression are different properties.
- `compartment`: the reported subcellular location of that endpoint, such as mitochondria, cytosol, nucleus or cell surface. Keep tissue/fluid in `specimen` and cell type in `cell_population`. Use null for unreported or inapplicable localization. Do not infer localization from general biological knowledge.
- `readout`: the directly observed or reported assay quantity, with normalization when stated: relative fluorescence (Fmax/F0), median fluorescence intensity, percentage of a parent population, calibrated concentration (ng/mL), etc. For derived analyses name the reported derived statistic. Use null if unspecified. Do not invent a calibration, unit or direct physical concentration from a proxy signal.
- `assay`: the method and its reported reagents/reporters. Preserve reporter names here even when the biological entity is known.

If the paper reports mitochondrial calcium influx assessed using Rhod-2 and expresses the signal as Fmax/F0, use `marker: "Ca2+"`, `property: "influx amplitude"`, `compartment: "mitochondria"`, `readout: "relative fluorescence intensity (Fmax/F0)"`, and `assay: "live-cell fluorescence imaging with Rhod-2"`. Use the paper's actual normalization; do not copy Fmax/F0 when it is unreported. A fluorescence ratio of 2.30 is not a calcium concentration. TRPM3 may be the investigated mechanism; calcium fluorescence does not establish TRPM3 abundance. Put stimulation or inhibition in `conditions`.

Preserve qualifiers that define a different entity, such as mitochondrial DNA, phospho-STAT3, soluble receptors, autoantibodies and positive/negative cell gates. Do not strip such qualifiers merely to shorten a name. If an observation directly concerns a probe signal itself, such as colocalization between two stains, retain the explicitly measured signal identities and describe that readout; do not rename a dye correlation as a calcium concentration or invent a biological target. Identical endpoints should use the same field roles across Results, tables and Discussion.

## Record rules

- One record describes one marker, measured property, experimental context and comparison. Keep different tissues, cell populations, timepoints, stimulation conditions and cohorts separate. Do not duplicate the same finding merely because it appears in both a table and prose.
- Follow the field roles above consistently. Keep each property and compartment explicit rather than hiding them in `marker` or only in `result`.
- `group` is the focal population or experimental condition. `comparator` is the reference population, baseline, range or associated variable. State timepoint/conditions explicitly for within-person changes. A correlation is not a group difference. No control means no invented healthy reference.
- `result` preserves the reported finding, including available values, units, effect size and uncertainty in a short string. Keep SD, SE, CI and ranges distinct; do not recalculate missing statistics or repair ambiguous OCR numbers. A null result means measured but no result reported.
- `direction` is relative to the stated comparator: higher/lower, positive/negative association, detected/not_detected, or the appropriate remaining schema value. `no_detected_difference` does not mean normal or equivalent. Use `equivalent` only for supported equivalence testing. Descriptive single-group values do not establish an abnormality.
- Add `specimen`, `cell_population`, `assay`, `timepoint`, `conditions` and `sample_size` when reported. Sample sizes must identify groups and units; cells or technical replicates are not independent patients. Conditions can include stimulation, intervention, covariates and pairing.
- Keep `nominal_p`, `adjusted_p` and `q_value` separate as reported strings, preserving inequalities and adjustment methods. Do not convert a bound into an exact number or invent an adjustment. If a reported p-value has unclear adjustment status, retain it in `result` or `notes` instead of guessing that it is nominal. A panel-wide significance cutoff is a selection rule, not each marker's observed p/q value; keep the cutoff in `notes`. Put ambiguity and necessary qualifications in `notes`.
- `evidence` contains one or more short, contiguous verbatim quotes from the supplied text. Separate nonadjacent passages into separate entries. Do not add ellipses, fix OCR or paraphrase a quotation. Include methods/table headers/footnotes as separate evidence when needed to establish the comparison. `location` identifies section, page, figure/table or cells when available.

## Which findings to include

Include original measured biological features and original analyses of the study's data. Clearly label derived pathway/enrichment/communication results as derived in `property` or `notes`; they are not direct measurements of every pathway member. Exclude cited findings, proposed mechanisms, assay reagents used only for gating/normalization, and standalone symptom or demographic results. Include symptom/sex associations when directly linked to a biological measurement.

For targeted assays, retain identifiable measured markers and their reported comparisons, including null findings. If explicitly measured with no result supplied, use result null and direction not_reported, with supporting measurement evidence. Do not create individual records for unnamed members of an omics panel.

For large omics panels, prioritize significant and near-significant features. Use the paper's declared criteria, including adjustment/effect-size requirements. Otherwise use p/q < 0.05 for significant and 0.05 ≤ p/q < 0.10 for borderline. When authors give no borderline criterion, the fallback borderline interval may supplement it; never replace a stricter stated significance criterion with the fallback significant threshold. Prefer the adjusted metric governing that contrast. A nominal p=0.01 with q=0.40 is not an adjusted significant finding; retain an explicitly author-highlighted nominal result only with that qualification. Preserve important prespecified or validation null results. A bound such as p<0.10 cannot by itself distinguish significant from borderline.

## Deliver the result

Use only this supplied paper version. Figure images and external supplements may be unavailable; do not infer their contents. An optional short `limitations` string can identify unavailable material or sections not finished. There is no coverage checklist, reviewer workflow, change log or self-assigned score.

Aim to recover all eligible findings in the available text. If output space is insufficient, close the JSON cleanly, return the records completed so far, and identify the remaining sections in `limitations`. A later request can address those sections. Do not silently drop records to satisfy an arbitrary top-N limit. If no eligible findings exist, return an empty list with a short explanation in `limitations`.

Return JSON without surrounding commentary. Do not run scripts: validation is performed separately by the person using the benchmark.
