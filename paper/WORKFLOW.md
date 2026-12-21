# Aloca Manuscript & Reproducibility Workflow

This document defines the engineering standards for the **Aloca** scientific paper, targeting `arXiv + TMLR` as the primary venue (with `AI Journey Science` or RUDN's `Discrete and Continuous Models` as mutually exclusive single-archival alternatives).

---

## 1. Display-Only Manuscript (Zero Copy-Paste)

No experimental metric, delta, standard deviation, or p-value may be typed manually into `.tex` files.

1. **Immutable Run Logs:** Every multi-seed run writes `results/<exp_id>.json` containing:
   - Full `git rev-parse HEAD` hash and clean-tree flag (`git_dirty`)
   - Exact random seeds (`[42, 123, 456]`)
   - Resolved YAML config snapshot
   - Library versions (`torch`, `transformers`, `peft`, `bitsandbytes`, CUDA)
   - Raw per-seed metrics and profiling measurements (`M_peak`, `T_warm`, `T_cold`, `T_route`, `T_load`)
2. **Automated Asset Generation (`scripts/build_paper_assets.py`):**
   - `paper/generated/metrics.tex`: LaTeX macros (e.g., `\newcommand{\AccMainOurs}{...}`) for all inline numbers.
   - `paper/generated/tables/*.tex`: Rendered via `pandas` + `Jinja2` using `booktabs` (`\toprule`, `\midrule`, `\cmidrule(lr){...}`, `\bottomrule`) and `siunitx v3` (`\sisetup{reset-text-series = false, text-series-to-math = true}`). No vertical rules, no `\resizebox`, rounding performed strictly in Python before writing `.tex`.
   - `paper/generated/figs/*.pdf`: Vector plots generated with `matplotlib` + `tueplots` sized to target venue column widths. Enforce `plt.rcParams["pdf.fonttype"] = 42` (zero Type 3 raster fonts) and colorblind-safe palettes paired with distinct linestyles and markers.
3. **One-Command Rebuild:** Pipeline orchestrated via script/Makefile so `paper/` always reflects the exact JSON logs in `results/`.

---

## 2. Anti-Hallucination Citation Pipeline (L0 + L1)

- **Never** generate BibTeX entries from LLM memory or copy unverified URLs from Deep Research reports.
- **Canonical Source of Truth:** Maintain `paper/references.bib` via **Zotero + Better BibTeX** (`Keep updated` auto-export) or direct unmediated API lookups (`OpenAlex`, `Crossref`, `DBLP`, `Google Scholar Labs`). Use a fixed ASCII citation key scheme and never regenerate keys once cited.
- **Normalization:** Run `Rebiber` (`rebiber -i paper/references.bib --used-in paper/*.tex --live-lookup --protect-titles --dry-run`) to upgrade arXiv preprints to official conference/journal entries where published.
- **Two-Level Verification:**
  - **L0 (Existence & Metadata):** Verify DOI/arXiv ID, authors, title, and year against authoritative APIs.
  - **L1 (Claim Faithfulness):** Audit with the Antigravity `citation-checker` plugin and manual inspection of primary PDFs/arXiv `.tex` sources to confirm cited works actually support the attributed claims.

---

## 3. Authorship, Privacy & Compliance Hygiene

- **Git-Tracked Drafting:** Write `.tex` prose with **one sentence per line** for clean `git diff`. Record explicit milestones with Git tags:
  - `pre-ai-draft` — author-written core arguments, hypotheses, and structure
  - `post-ai-edit` — after localized copy-editing or LaTeX formatting assistance
- **AI Disclosure:** Tailor disclosure strictly to the target venue (`arXiv` and `TMLR` policies verified against the current CFP prior to submission). Document methodological vs. copy-editing usage transparently.
- **Privacy Red Zone:**
  - Do **not** upload unpublished manuscript drafts to personal Gemini App with History ON or to Google Workspace Experiments.
  - Keep **Gemini Notebook** strictly standalone on `notebook.google.com` (do not open research notebooks inside the personal Gemini App interface).
  - Note that **Google Deep Review** (`research.google/deepreview`) retains uploaded PDFs for 1 year — verify confidentiality comfort before submission.
- **Data vs. Conceptual Figures:** Quantitative plots must come strictly from executable Python scripts. Any generative image tool (e.g., PaperVizAgent / Nano Banana 3) is allowed only for conceptual architecture diagrams with manual verification of arrows/labels and SynthID/C2PA disclosure checks.

---

## 4. Pre-Submission Verification Gates

1. **Math & Formulas:** Check derivations with `SymPy` and numerical sanity scripts in Python (mitigating LLM proof sycophancy).
2. **Adversarial Cross-Model Review:** Run an independent model family (no numeric scoring prompt) instructed to find fatal flaws, missing ablations, and claim-to-log mismatches. Manually triage all flags.
3. **Technical PDF Audit:**
   - Verify `pdffonts` shows zero Type 3 fonts.
   - Verify zero leftover `TODO`, draft comments, or prompt-injection-like text in `.tex`.
   - Verify anonymity (for double-blind review if applicable) and page/formatting rules.
4. **Submission Rule:** Post preprint on `arXiv` + submit to **strictly one** peer-reviewed archival venue.
