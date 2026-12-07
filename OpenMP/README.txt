FINAL COLLISION DETECTION BENCHMARK PACKAGE

Included:
- csv/: cleaned scene-level data and aggregate tables (600 rows across 1/2/4/8/16 thread configurations)
- figures/: six 300-dpi PNG figures suitable for paper and presentation
- Methodology_and_Paper_Figure_Notes.docx: methodology and ready-to-adapt figure captions/discussion
- Benchmark_Methodology_and_Summary_Tables.xlsx: methodology worksheet plus summary worksheets
- METHODOLOGY_AND_DATA_DICTIONARY.txt: plain-text reproducibility notes
- PAPER_FIGURE_EXPLANATIONS.txt: concise captions and interpretation paragraphs

Key verified results:
- 120 scenes per thread configuration; 600 total records.
- Selector accuracy: 91.7% at 1, 2, 4, and 16; 90.0% at 8.
- Parsed collision-correctness pass: 120/120 scenes in each configuration.
- Mismatches are concentrated in the 2,000-sphere UNIFORM scenes.
- The available-thread setting is distinct from the adaptive policy's selected thread count.

Important:
Do not call the selector accuracy collision accuracy or speedup.
Do not claim all algorithm stages are parallel: spatial data-structure construction / SAP preparation have sequential portions.
If the rules were adjusted after examining these benchmark scenes, describe these as development benchmark results and evaluate on genuinely untouched scenes before claiming generalization.
