# Source Coverage Audit

- Overall verdict: PASS_WITH_NOTES
- Reviewer: production agent
- Date: 2026-07-15

## Required Hard Checks

- No `must-use` source unit is missing: `yes`
- Omitted `should-use` units have explicit reasons: `yes`
- `deck-request.md` constraints are preserved: `yes`
- Important examples are present in slides, speaker notes, or appendix: `yes`
- Source richness was not reduced to a thin summary: `yes`

- Must-use source omitted: NO
- Should-use source omitted without reason: NO
- Deck-request constraint lost: NO
- Important canonical example lost: NO
- Speaker notes missing: NO
- Thin-summary failure: NO
- Unsupported product-generation claim introduced: NO
- External asset without provenance/license record: NO

| Coverage area | Status | Evidence |
|---|---|---|
| 14 canonical slides and order | PASS | final shared model contains 14 canonical titles |
| speaker notes | PASS | all 14 model slides and PPTX notes slides present |
| GPU strongest form | PASS | slides 3, 6, 9 |
| TOPS and three-step comparison procedure | PASS | slide 5 |
| supply→waiting→utilization→metrics | PASS | slide 9 visible causal chain |
| Llama 3 operator structure | PASS | slide 10 node/typed-edge artifact receipt |
| 10→11 continuity | PASS | same mask-inclusive base topology and anchors |
| NPU synthesis boundary | PASS | slides 9 and 11 labels/caveats |
| AOT error vs eager CPU behavior | PASS | slide 11 separate boundary boxes |
| NVIDIA/RBLN equal-depth software path | PASS | slide 12 |
| workload contract and dated public-result boundary | PASS | slide 13 |
| condition fit ≠ NPU win | PASS | slide 14 screen and notes |
| official external figure | PASS_WITH_NOTES | Google Cloud TPU crop, visible example label, source URL and CC BY 4.0 manifest/footer |

The exact lab RBLN hardware generation remains unknown. No generation-specific benchmark or floorplan claim was introduced.

## Overall Verdict

- Overall verdict: `PASS_WITH_NOTES`
