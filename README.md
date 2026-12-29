# Lucky Losers and Close Calls: Does Grand Slam Main-Draw Entry Change Tennis Careers, or Just Ranking Points?

Replication package for the working paper by Saurabh Kumar (Independent Researcher, Austin, TX;
[sorukumar.com](https://sorukumar.com); ORCID [0009-0004-7944-3492](https://orcid.org/0009-0004-7944-3492)).
Working Paper: **[SSRN Abstract #7880979](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7880979)** (Sports Economics / Empirical Microeconomics; JEL: `Z20; Z22; C12; C21; J24`).
Peer-review targets: *Journal of Sports Economics* (JSE) / *Journal of Quantitative Analysis in Sports* (JQAS).  
Interactive companion: [Tennis Analytics — The $48,000 Qualifying Match](https://sorukumar.github.io/tennis-analytics/qualifying-paycheck/).

## Key findings

- **No lasting career dividend:** Across both designs and all clean windows, none of four primary outcomes (24-month activity, 24-month log ranking points, Year-2 Top-100 entry, or 12-month frozen-Elo win rate) survives Holm multiplicity correction in unadjusted tests. Pooling all 433 clean full-span deciding-set pairs bounds 24-month career survival within $\pm 4.0$ percentage points of zero (TOST $\pm 5$ pp equivalence $p = 0.007$).
- **Year-1 Top-100 gains reflect deep-run ranking-point accounting:** Across 206 eligible primary close-match pairs (47.5%–52.5% point share; first-stage main-draw entry jump $+83.1$ pp), qualifiers reach the Top 100 by $+8.7$ pp more often in Year 1 ($p = 0.096$; $+10.0$ pp adjusted, $p = 0.033$). Crediting each loser with their opponent's net Grand Slam points (subtracting any lucky-loser points the loser received) accounts for $+4.9$ pp ($[+1.6, +8.1]$, 56% unadjusted / 50% adjusted) and leaves statistically null residuals ($+3.9$ pp unadjusted, $p = 0.50$; $+5.0$ pp adjusted, $p = 0.267$).
- **First-round bonuses barely matter; the deep-run channel explains the ATP–WTA gap:** First-round exits (69.8% of qualifiers) explain $+0.0$ pp of Top-100 entry in the primary window. On the WTA (best-of-three main draw), 35.6% of qualifiers reach R64+ (vs. 26.8% on best-of-five ATP) and earn steeper incremental points, producing a $+14.1$ pp raw Year-1 gain ($+10.3$ pp mechanical, 73%) vs. $+5.5$ pp on the ATP ($+1.6$ pp mechanical)—leaving virtually identical null residuals on both tours ($+3.8$ pp WTA vs. $+3.9$ pp ATP).
- **Honest precision bounds:** Paired-bootstrap share intervals remain wide ($[17\%, 350\%]$ in the primary window), so the data cannot separate pure accounting from modest Year-1 non-mechanical channels; upper 95% confidence limits exclude non-mechanical Year-1 residuals above $14.0$ pp unadjusted ($13.8$ pp adjusted).

All reported statistics are generated deterministically into `paper/numbers.tex` and `data/engine_results.json` (`v3.2`).

## Structure

- `src/01_q3_engine.py` — single deterministic pipeline (verifies all 165 frozen input files via SHA-256, builds Q3 panels and leak-free all-level Elo ratings, runs both designs and the net-of-LL 52-week counterfactual, and writes all tables, figures, and macros).
- `data/MANIFEST.json` & `data/expected_input_hashes.json` — pinned mirror commit (`8373358735`), input and output SHA-256 checksums, licenses, and CC BY-NC-SA 4.0 changes-made disclosure.
- `data/engine_results.json`, `data/slot_audit.json`, `data/power.json` — complete estimates, diagnostics, and power tables.
- `paper/main.tex`, `paper/references.bib`, `paper/numbers.tex` — manuscript, verified bibliography, and auto-generated macros.
- `paper/tables/tab1`–`tab4` & `paper/figures/fig1`–`fig4` — generated LaTeX tables and vector PDF figures.
- `verify.sh` — end-to-end macro parity, SHA-256 checksum, path-leak, and writing-hygiene audit (`scripts/check_writing.py --ssrn`).

## Reproducing the results

```bash
pip install -r requirements.txt
python3 src/01_q3_engine.py          # verifies input checksums and regenerates all outputs
cd paper && latexmk -pdf main.tex && cd ..
./verify.sh                          # verifies macros, checksums, and writing-guide checks
```

## Data source, attribution, and licenses

Match and ranking records originate from **Jeff Sackmann / Tennis Abstract** (`tennis_atp`, `tennis_wta`, originally on GitHub and subsequently made private) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), fetched from the pinned public mirror <https://github.com/Aneeshers/tennis-sackmann-archive> at commit `83733587353df8a41f2fd4f516147d5aa83f5a8d`.

- **Code (`src/`, `verify.sh`):** MIT License (`LICENSE`).
- **Derived aggregate data, tables, and figures (`data/*.json`, `paper/tables/`, `paper/figures/`, `paper/numbers.tex`):** CC BY-NC-SA 4.0 (`LICENSE-DATA`). Reuse requires attribution to Jeff Sackmann / Tennis Abstract and this paper, non-commercial use, and ShareAlike distribution. SSRN's non-exclusive working-paper distribution is compatible with CC BY-NC-SA 4.0; formal commercial journal publication requires either a publisher carveout or rights-holder permission.
