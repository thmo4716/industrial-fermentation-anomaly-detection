# GitHub publication checklist — safe, deliberate V1 release

This document assumes a local Windows repository and Anaconda Prompt. It does not perform any external action. The new documentation is a candidate; model binaries and datasets remain local. Do not publish until rights and privacy checks are complete. If the local repository's history has already tracked sensitive files, a new clean public repository with approved files is safer than pushing that history.

## 1. Prepare and retain evidence

- [ ] Keep the original working repo and backups of its README/config/Phase 6 frozen artifacts.
- [ ] Merge publication extension. Review new landing page, all figures, reports, model cards, author metadata, CITATION.cff.
- [ ] Run `python scripts/check_publication.py` and the relevant local phase tests. Preserve code hashes; do not modify frozen pipeline code.
- [ ] Preserve private full campaign audit output (25 batches, 28,750 rows), original/source hashes, MATLAB runtime/provenance, profile/prediction/validation manifests and true labels. The reviewer did not receive the full audit console output.
- [ ] Confirm actual source dataset/simulator/dependency terms and rights to publish original analysis, aggregate results and screenshot. Credit sources; select a license only if authorized. No code license assigned by this package.
- [ ] Confirm screenshots and notebooks contain no proprietary information, personal paths or credentials.

## 2. Create clean notebooks for publication

Keep original executed notebooks in the private working copy. From the local original root, produce clean copies in a *new* sibling directory:

    python scripts/prepare_public_notebooks.py --source notebooks --dest "..\indpensim-public-notebooks"

Review clean cell source too (markdown and code may include private data/paths). Do not overwrite the local executed notebook evidence. In the publication copy/branch, use the cleaned notebooks in place of executed notebooks; keep original sources if safe. Clear notebook output does not automatically sanitize text or embedded attachments.

## 3. Review Git status and ignore rules

Merge the supplied template into your existing root .gitignore (not a replacement). Ignore data, models, raw export files, MATLAB sources, generated reports, private logs and credentials. Gitignore is not retroactive. Explicitly review tracked files and history; do not use a blanket git add . from a data-science working repository.

    git status --short
    git remote -v
    git ls-files
    git ls-files -ci --exclude-standard
    python scripts/check_publication.py --git-audit

The optional audit inspects tracked/staged path patterns, large tracked files and notebook outputs. It is deliberately conservative, NOT a secret scanner or full history audit; review text, prior commits, LFS objects, embedded credentials, CSVs and notebook cells yourself. If anything is flagged, stop. Tracked secrets require revocation/rotation plus history remediation; deleting them from the latest commit is insufficient. For untracked local files, ignore is usually enough. For previously tracked non-sensitive generated files, only after review use explicit `git rm --cached <path>` (does not remove working bytes, does not clean history). For sensitive prior history, never push it; create a fresh private publication copy with only approved paths and clean notebooks.

For a new **clean publication copy** with no Git history, initialize if necessary:

    git init -b main

Do not reinitialize an existing repo. Keep the frozen working repository separate from clean public repository if needed. The README will still describe reproduction, not pretend the user can run without inputs.

## 4. Stage only reviewed files

From the publication copy/root, after checking paths exist and are safe:

    git add README.md CITATION.cff .gitignore
    git add docs/publication scripts/check_publication.py scripts/prepare_public_notebooks.py scripts/render_publication_figures.py
    git add src config tests app notebooks examples
    git add requirements.txt requirements-phase4.txt requirements-phase4-lstm.txt requirements-phase6-dashboard.txt
    git add docs/PHASE2.md docs/PHASE3.md docs/PHASE4.md docs/PHASE5.md docs/PHASE6.md

Review every file. Adapt examples/docs/requirements paths to the actual local repo; skip absent files and add other approved Phase 1–6 guides/metadata explicitly. Do not stage arbitrary top-level CSV, MAT, simulator files, source exports or local requirements lockfile before review. Preserve the reviewed original Phase 1 ingestion README (e.g. docs/PHASE1_ORIGINAL.md) if it is the only guide. Stage it explicitly after checking. Old planning docs that say independent validation pending should be explicitly marked historical and linked to the final V1 results.

    git diff --cached --stat
    git diff --cached --name-only
    git diff --cached --check
    python scripts/check_publication.py --git-audit
    git status --short

Only after audit and manual review, commit:

    git commit -m "Document V1 frozen IndPenSim monitoring and independent simulated evaluation"

If the codebase is not yet in Git, a single well-reviewed initial publication commit is fine. Do not invent historical commit dates or test results.

## 5. Push to GitHub when ready

Create a new GitHub repository named `industrial-fermentation-anomaly-detection` (suggestion), initially private so you can inspect rendered Markdown and files. If using an existing remote, verify its exact URL and branch; do not add a duplicate remote or overwrite it. For a new empty GitHub repository without initialized README/license, example commands (replace YOUR-USERNAME with your actual username):

    git remote add origin https://github.com/YOUR-USERNAME/industrial-fermentation-anomaly-detection.git
    git branch --show-current
    git push -u origin main

Use the actual intended branch if not main. Authenticate via your usual GitHub workflow; never paste access tokens into the repository. Do not force push. If repo is not empty or has unrelated history, stop and review before pushing or merging.

Inspect the private GitHub copy, root README, all relative links, images, rendered results and the tracked files list. Confirm history as well as current contents. Only then switch visibility to public if source/rights clearance and privacy checks pass.

## 6. Portfolio release when ready

After reviewed commit, create annotated tag and push it only after repository verification:

    git tag -a v1.0.0 -m "Research prototype: independent simulated evaluation complete"
    git push origin v1.0.0

Use the draft [release notes](RELEASE_NOTES.md) in GitHub Releases. Set concise description: "Domain-informed industrial fermentation anomaly detection with frozen model inference, event-level evaluation and Streamlit replay." Suggested topics: python, fermentation, bioprocess, anomaly-detection, process-monitoring, pca, autoencoder, machine-learning, streamlit, reproducible-research.

Pin the finished repository to the GitHub profile. Add a LinkedIn Featured project link after the URL exists. Use the documented 90% primary event detection and 24-minute detected-event median latency together with the failed acceptance criteria, not a claim of a production-qualified model. The project demonstrates sound engineering and scientific interpretation even where gates failed.

## 7. After publication

Protect the V1 tag and archived outputs; keep any V2 exploratory work in a separate branch/repo and generate new independent evaluation data. For issues, share minimal synthetic examples or sanitized aggregates, never manufacturing or source data.
