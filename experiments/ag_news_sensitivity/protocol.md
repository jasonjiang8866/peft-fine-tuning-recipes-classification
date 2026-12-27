# Scope and sequence

Use Qwen3.5-2B 17 matched seed pairs, fixed 200 updates, official 1,024-row test. No tuning or new Qwen runs.

P1. Freeze PR #36 membership. Compare exclusions and existing first readings against original. Keep independent reviews separate.

P2. Shuffle 258 rows with any change of correctness before reading them. Hide original labels and vote counts. Record a first choice for the main news event, optionally a second defensible choice for a domain or angle. Use ? only when there is no defensible choice. Use W World (also civic, policy and general news), S Sports, B Business (markets, finance, firms and transactions), T Sci/Tech (science, medical findings, technical products, systems). Read all rows before rejoining votes. One model-assisted reading, no independent human adjudication.

P2 primary descriptive stress. Replace only single-choice disagreements with the first reading. Secondary variants include exclusion of those disagreements and replacement by all first choices, including ambiguous lead choices. Quantify effects by source class and interaction with net corrections. Contrast exact bounds allowing any of four shared labels versus the recorded alternatives plus the original. Selection is fixed. Intervals for each scenario do not quantify selection or label uncertainty.

P3. Probe how publisher and headline cues change a fixed linear comparator on new synthetic validation stories. Run both directions with matched facts and controlled title/source variants. Keep any new Qwen predictions pending. No original test texts for designing intervention wording.

P2 post-hoc stress. Keep each of the 24 labels in turn. Drop both members of two related-story pairs (1066+1183 and 5233+5293) from the two evaluations as an event sensitivity check. Titles and descriptions were used to identify thematic overlaps. This does not establish exact duplication.

P3. Reuse the existing lexical comparator. From the 12,000 reserved training rows, withhold all 1,024 validation rows and drop normalized full-text matches to either fitting or frozen validation material. Remove explicit leading and trailing wire tags. Compare masked full versus masked description only. Cross two headline angles with source present or absent on 16 synthetic validation-only texts, eight per hypothesis. Report transitions and class counts only for the synthetic texts.

P2 secondary check after the 24-row result. Include all 43 rows with Business and Sci/Tech as the two readings in either order. Apply one rule to all 43, first choice, all Business, or all Sci/Tech. Hold their membership and the other 981 labels fixed.
