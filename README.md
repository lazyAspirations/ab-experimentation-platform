# A/B Experimentation & Rollout Platform

A lightweight online experimentation engine for evaluating model and software changes safely before full rollout. It combines deterministic traffic bucketing, telemetry sanity checks (SRM), multiple-testing-adjusted hypothesis tests, guardrail protection, and Bayesian decision risk.

## Pipeline Stages
1. **Deterministic routing (`src/router.py`):** Orthogonal SHA-256 hashing separates enrollment traffic ramp-up from control/treatment assignment so user bucketing remains sticky and unbiased.
2. **Sample Ratio Mismatch check (`src/stats.py`):** Exact 1-df chi-square test halts analysis (`HOLD_SRM_DETECTED`) whenever split telemetry diverges significantly from the configured traffic share.
3. **Primary & guardrail analysis (`src/stats.py`):**
   - Conversion rate (primary KPI): pooled two-proportion z-test with unpooled 95% confidence interval.
   - Latency in ms (guardrail): two-sided Welch's t-test with Welch-Satterthwaite degrees of freedom.
   - Multiple-testing control: step-down Holm-Bonferroni correction across both metrics.
   - Bayesian view: conjugate Beta-Binomial posterior win probability and expected loss.
4. **Automated rollout gate (`src/engine.py`):** Emits `SHIP_TREATMENT`, `ROLLBACK_GUARDRAIL_FAIL`, `KEEP_CONTROL`, `HOLD_SRM_DETECTED`, or `HOLD_UNDERPOWERED`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt

# Run three reproducible scenarios (healthy win, SRM bug, latency regression)
python -m src.simulate

# Run unit tests
pytest -v
```

## Included Scenarios (`src/simulate.py`)
- **`healthy_win`:** Balanced traffic split, positive conversion lift, unchanged latency → expected decision `SHIP_TREATMENT`.
- **`srm_broken_router`:** Simulated 25% telemetry loss on treatment logs → expected decision `HOLD_SRM_DETECTED`.
- **`latency_regression`:** Higher conversion accompanied by a +35 ms latency spike → expected decision `ROLLBACK_GUARDRAIL_FAIL`.

## License
MIT — Aissat Moncef (`lazyAspirations`)
