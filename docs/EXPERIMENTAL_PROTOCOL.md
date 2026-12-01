# Experimental protocol

MoTiP: Motif-conditioned virtual tissue perturbation in computational pathology.

Protocol documentation version: 2026-12-02.

This document describes the response models, evaluation rules, implementation
parameters and training-side target selection used in the paper. The main article
defines MoTiP and reports the results; the sections below provide the detailed
protocol and analysis-to-model mapping.

- [1. Response models and motif candidates](#1-response-models-and-motif-candidates)
- [2. Known-rule benchmarks and sensitivity protocols](#2-known-rule-benchmarks-and-sensitivity-protocols)
- [3. Representation and perturbation implementation](#3-representation-and-perturbation-implementation)
- [4. Cross-cancer target selection and tuning](#4-cross-cancer-target-selection-and-tuning)
- [5. Implementation and configuration locations](#5-implementation-and-configuration-locations)

## 1. Response models and motif candidates

The table below maps each analysis to its response model and training scope. Clinical-plus-tissue (CT) predictors combine age, sex and recorded AJCC stage with tissue features; tissue-only (T) predictors omit clinical inputs. The learned dictionary, input schema, transformations, coefficients and baseline survival functions remain frozen during perturbation. Target compositions and roles are fixed before evaluation. IHGC applies the gastric components without refitting; PAAD and COAD learn corresponding components within their own training scopes (main article, Section 4.7).

| Analysis task | Response model | Training / evaluation scope | Input representation | Held fixed |
|---|---|---|---|---|
| Known-rule structural identification | Fifteen specified rules | Gastric scaling: 48 development cases; cross-cancer scaling: training patients | Standardized area, pair-density and motif-contrast factors | Rules, scaling and decoder across designs |
| C02/C03 quantity, allocation and relation probes | Extended 16-type CT | TCGA-STAD source-held-out analyses; IHGC uses gastric fit 25 | Area- and opportunity-normalized motif counts | Predictor; donor, composition and actual $k$ matched in paired transfers |
| Triangle relation-position probes | Closed-member triangle model | TCGA-STAD TSS-grouped held-out folds | Closed-triangle quantity and allocation | Predictor; matched donor, composition and actual $k$ |
| Primary gastric tissue-area efficiency | Closure-complete CT | Gastric source-fold fit 25; IHGC without refitting | Coarse features and closed/open triangle inputs | Predictor, budgets and response criterion; replacement matched in targeting contrasts |
| Gastric area-efficiency sensitivities | Nine-type CT/T; closure-complete T | Corresponding gastric source-fold fit 25 models | Nine-type motifs or closure-complete triangles | Each predictor and the common perturbation paths |
| Same-instance context and triangle accounting | Closure-complete CT; T for internal context | Gastric models; fit 25 for same-instance analysis; IHGC without refitting | Closed/open triangle inputs and accompanying features | Predictor and original region identities |
| C02 accounting and relation-dose analyses | Extended CT for C02; closure-complete CT for triangles | Gastric frozen fits; dose analyses also use fit 28 | Target and all accompanying model inputs | Predictor; common patients for $k=1,2,4$ doses |
| PAAD and COAD evaluation | Cancer-specific CT/T | Five outer folds; three-fold inner selection within each cancer | Independently learned tissue states and model features | Training-defined targets, representation and predictor per held-out fold |

### 1.1 Motif representations and candidate selection

Coarse tissue features describe C/P/U dyads, paths and triangles through global shares and local distributions. Exact-motif inputs use area- and opportunity-normalized counts or triangle quantity and allocation coordinates, followed by a ridge-penalized Cox increment.

C02 and C03 belong to the original nine-type motif representation. Both contain a,c=S01 and b,d=S15, contacts ab/bc/cd and proximities ac/bd; ad is absent in C02 and is P in C03. Their shared composition supports paired quantity, edge-type and background comparisons. The extended 16-type representation adds seven edge variants.

The coarse U-triangle branch contains 4,083 rooted families and 1,501 unordered tissue-state compositions. Training screening considered net and component responses and prespecified shared-state groups, selecting at most five compositions per fold. Exact C/P members and specified open configurations define relation and allocation probes. S01/S11/S14 compares positions of two C edges and one P edge; S01/S12/S14 compares C/P/0 relations. S02/S02/S19 supplies PCC/PCP/PPP, open counterparts and an editable S02 role. Development-cohort prognostic models characterized these targets; configurations and roles were frozen before evaluation.

The nine-type, extended 16-type, closed-member triangle and closure-complete models are frozen separately. Their computational identifiers are `OLD9`, `EXT16`, `TRI_COMPOSITION110` and `CLOSURE_FULL111`, respectively. The closure-complete model includes the specified open configurations alongside closed triangles. Fit 25 and fit 28 identify frozen source-fold model instances used by the corresponding analyses.

Backbone survival $S_{\mathrm{backbone}}$ is combined with motif increment $\delta_{\mathrm{AP}}(G)$; CT additionally includes clinical covariates $c$:
$$
\begin{aligned}
S(t\mid G,c)&=S_{\mathrm{backbone}}(t\mid G,c)^{\exp(\delta_{\mathrm{AP}}(G))},\\
R_{730}&=1-S(730).
\end{aligned}
$$
Responses are evaluated with the frozen baseline survival function and coefficients.

IHGC clinical mapping treats age as years, stage labels as I/II/III and sex as 1=male/2=female, following the spreadsheet header. Fixed clinical offsets cancel from $\Delta\eta$ and four-state contrasts; probability changes depend on the mapped baseline risk.

### 1.2 Gastric response-model characterization

Discrimination uses the inverse-probability-of-censoring-weighted C-index truncated at 730 days (C730), with censoring weights estimated in training folds ([Uno et al., 2011](https://doi.org/10.1002/sim.4154)). CT nine-type and extended 16-type models scored 0.6703 and 0.6736 across five repeated five-fold patient evaluations, and 0.6452 and 0.6491 across five TSS-grouped folds. Closure-complete CT scored 0.6668 in a separate three-fold evaluation, weighted by held-out sizes of 59, 73 and 53. These values characterize the gastric response models; the perturbation comparisons hold the fitted response function fixed.

## 2. Known-rule benchmarks and sensitivity protocols

### 2.1 Response rules, scaling and decoding

The gastric benchmark uses 15 linear rules over the factors defined in Section 3.5 of the main article. These comprise six signed single-factor rules, four sign combinations for each $f_{\mathrm a}$/$f_{\mathrm m}$ and $f_{\mathrm p}$/$f_{\mathrm m}$ pair, and the null rule. Nonzero coefficients have magnitude 0.01. Five families (area, pair density, motif contrast, mixed and null) receive equal weight, with equal rule weights within each family.

Factors use interquartile-range scaling from 48 original development cases, with equal patient weights and a standard-deviation fallback. The SVD relative singular-value cutoff and row-space residual tolerance are both $10^{-8}$. Coefficients within $\pm0.001$ count as zero. PAAD and COAD use training-derived factor scales as described in Section 4.7 of the main article.

### 2.2 Noise and shared observations

Graph states and perturbation order remain fixed. Additive Gaussian response noise uses $\sigma=10^{-6}$, $3\times10^{-6}$, $10^{-5}$, $3\times10^{-5}$, $10^{-4}$, $3\times10^{-4}$ and $10^{-3}$, with 512 repetitions. Methods share observations for identical states, including the baseline. Distinct nonbaseline differences therefore have variance $2\sigma^2$ and covariance $\sigma^2$; duplicate states reuse observations. A common generalized least-squares decoder uses this covariance.

A 95% coefficient confidence interval above +0.001 or below $-0.001$ indicates a positive or negative coefficient, respectively. An interval within this band indicates zero; other cases remain uncertain. Correctness uses normalized trapezoidal integration over $\log\sigma$. Uncertain coefficients remain in the all-patient denominator.

### 2.3 Specified nonlinear responses

Two mappings test saturation and abundance-modulated structure, respectively:
$$
\begin{aligned}
\Phi_{\mathrm{SAT}}(f_{\mathrm a},f_{\mathrm p},f_{\mathrm m})
&=(\tanh f_{\mathrm a},\tanh f_{\mathrm p},\tanh f_{\mathrm m}),\\
\Phi_{\mathrm{INT}}(f_{\mathrm a},f_{\mathrm p},f_{\mathrm m})
&=(f_{\mathrm a},f_{\mathrm p},f_{\mathrm m}[1+0.5\tanh f_{\mathrm a}]).
\end{aligned}
$$
Both mappings act on absolute standardized factors before differencing. Decoders know the mapping but not the coefficients; the two integrated scores receive equal weight.

## 3. Representation and perturbation implementation

### 3.1 Tissue-state learning and state-count selection

The frozen UNI2-h encoder represents quality-controlled 112-µm H&E patches. Within-slide K-means with 50 clusters supplies local means for global clustering, using global scaling, patient-area weighting and 32-dimensional PCA learned from within-slide residuals. Direct assignment to 20 frozen global prototypes defines states S00–S19.

State-count screening compared 10–200 states across five seeds using cluster means and standard deviations. In 100 patients, 20 states maximized the composite of cross-seed agreement, separation and reference-tissue coverage under 32- and 128-dimensional PCA. The final mean-only representation retained this state count.

### 3.2 Patch ordering, paths and spatially matched controls

Original eligible patches follow a fixed parent-and-patch hash order, with at most one patch per parent region. The longest nested prefix within the actual-area budget receives the recipient label. Global paths take the largest complete channel-transition plateau within budget. MF/MR average seeds 20261015, 20261016 and 20261017 within patients; GF/GR use one deterministic path. MF/MR share masks, as do GF/GR; gastric fixed replacement uses S19.

Gastric M-ID uses MF seed 20261015 for its two tissue edits and S02–S02 edges for its three relation edits. Each relation edit removes one unique region pair. Missing targets, duplicate states and no-actions retain their budget positions.

R/L retain these two tissue edits and three single-edge operators. R samples registered S02–S02 P pairs without motif filtering. L excludes the target pair and matches within-slide log areas, C/P/U degrees, minimum gap and marginal one-hop tissue composition, standardized on 48 development cases. Area, degree and gap use one-standard-deviation calipers. Five seeds (2026102301–2026102305) sample without replacement among ten nearest eligible alternatives. L comparisons require alternatives for every active perturbation and seed.

### 3.3 Conditional-probe coordinates and dose matching

Exact-count models use area- and opportunity-normalized inputs:
$$
\begin{aligned}
a_m&=\log(1+N_m/D_A),\\
p_m&=\sqrt{N_m/O_n}.
\end{aligned}
$$
$N_m$ counts motif type $m$, $D_A$ is the area denominator, and $O_n$ counts opportunities for order-$n$ motifs. Both coordinates encode abundance; $p_m$ is distinct from proximity relation P. Quantity probes decrease $N_m$ by feasible integer $k$ and update both coordinates. Joint reductions preserve selected count ratios whenever integer changes permit.

Allocation transfers set $N'_m=N_m-k$ and $N'_j=N_j+k$, so $N'_m+N'_j=N_m+N_j$. Donor and recipient types have separate coordinates and fitted coefficients. Paired comparisons require the same donor motif and actual $k$. Nominal fractions $q=0$, 0.1, 0.25, 0.5, 0.75 and 1 are mapped to integers, with complete enumeration for low counts. Other coordinates and normalization denominators remain fixed.

Triangle representations encode total count $N_R$ as $\log(1+N_R/D_A)$. Type proportions relative to a training reference enter a fixed contrast basis scaled by this total coordinate. Proportional reduction lowers quantity at fixed allocation; selective reduction is compared with an equal total loss distributed proportionally. Donor–recipient transfer changes allocation at fixed $N_R$. Closed-to-open transfer preserves the represented closed-plus-open total while reducing closed triangles.

Held-out C02/C03 quantity and allocation probes use nominal $q=0.5$ and actual integer $k$; ratio-preserving joint half-doses include 32 eligible patients. Triangle relations follow (a,b), (a,c), (b,c) in canonical state order. S01/S11/S14 transfers equal $k$ from CCC to CCP/CPC/PCC; S01/S12/S14 compares CCC/CPC/C0C. S02/S02/S19 probes remove the S02–S02 P edge while retaining both S02–S19 relations.

Graph-relation responses average fixed seeds within patients. Single-edge results use all patients with the target edge; $k=1,2,4$ doses use patients supporting four distinct edits, each starting from baseline. Four-state experiments follow one fixed original PCC instance per patient. Intervention units are input coordinates, registered region pairs and patch area for conditional probes, relation edits and relabeling, respectively.

### 3.4 Contribution accounting and small-response handling

The main article's response-accounting identity sums transformed-input contributions on the $\eta$ scale. The four groups comprise target-motif inputs, other exact-motif or composition inputs, coarse global inputs, and local distributions or flags. Triangle target groups contain all represented configurations with the selected tissue-state composition. Fixed clinical inputs contribute zero change; event probability is computed from the complete survival function.

For the cancellation index $K$, absolute-contribution sums at or below $10^{-12}$ make the index undefined; sums at or below 0.001 are flagged as small. Directional disagreement requires target and complete responses on opposite sides of the $\pm0.001$ $\eta$ band. Seed-level indices and indicators are averaged within patients.

### 3.5 Response thresholds and cross-cancer protocol reuse

Gastric area sensitivities use absolute responses of 0.05 and 0.2 pp and $|\Delta\eta|\geq0.005$, retaining patients, paths, area ceilings and scoring. The primary risk-response threshold is 0.1 pp.

PAAD and COAD use the same five area ceilings and response thresholds, with three MoTiP paths and identical masks across recipients within each location rule. Factor scales and matching covariates come from the corresponding training patients. State identifiers are specific to each learned dictionary.

## 4. Cross-cancer target selection and tuning

### 4.1 Training scopes and regularization

PAAD and COAD use five event-stratified outer folds and three-fold inner selection. Dictionaries, transformations, motif candidates and CT/T predictors are learned within the corresponding training scopes and frozen for held-out perturbations. Backbone tuning uses inner-fold C730. Motif increments use a paired one-standard-error ridge rule with penalties 0.01–100 in PAAD and 0.01–10 in COAD.

### 4.2 PAAD target selection

PAAD targets repeated-state triangles with two source regions and one recipient. Eligible training families require nonzero gross contribution, positive factor scales and support from at least 20 patients across three TSS groups. Supporting patients require PCP and source area accommodating one full patch at the 2.5% ceiling. The 20 highest-contribution candidates are ranked by budget-supported PCP coverage, all-three-closed-background coverage, gross contribution and canonical order.

### 4.3 COAD target selection

COAD ranks repeated-state triangles by mean absolute net contribution in training CT, then sum-absolute component contribution, training support and canonical state order. Support must reach 10% of training patients, rounded up with a minimum of 10. Budget-feasible actions under all three MoTiP seeds and G must occur in at least the same number of training patients. The highest-ranked eligible candidate defines the primary role; up to four additional supported compositions provide structural probes.

In both cancers, the repeated state supplies the source and the distinct state supplies fixed replacement. Held-out eligibility requires nonzero source area and an original PCP role. All candidate ranking and support checks use training patients.

## 5. Implementation and configuration locations

| Protocol component | Implementation and recorded configuration |
|---|---|
| Task-to-model and historical-name mapping | [Paper-to-code map](PAPER_TO_CODE.md); [terminology](TERMINOLOGY.md) |
| Gastric representation and model fitting | [Training source](../reference/gastric/training_core/); [representation source](../reference/gastric/ecology/) |
| Gastric identification and response decoding | [Identification source](../reference/gastric/identification_efficiency/); [recorded configuration](../protocols/gastric/identification/protocol/CONFIG.json) |
| Gastric noise and nonlinear rules | [Noise source](../reference/gastric/query_noise/); [nonlinear source](../reference/gastric/nonlinear/) |
| Gastric crossed location/replacement controls | [Internal configuration](../protocols/gastric/internal_crossed/plan/CONFIG.json); [IHGC configuration](../protocols/gastric/external_crossed/plan/CONFIG.json) |
| Random-edge and spatially matched controls | [Gastric controls](../reference/gastric/same_permission/); [PAAD matching](../workflows/paad/code/matching.py); [COAD controls](../workflows/coad/code/local_method/same_permission.py) |
| Count, allocation and relation probes | [Gastric count probes](../reference/gastric/conditional_probes/); [triangle probes](../reference/gastric/triangle_probes/); [graph edits](../reference/gastric/graph_edits/) |
| Full response accounting | [Gastric accounting](../reference/gastric/mechanism/); [PAAD ledger](../workflows/paad/code/ledger.py); [COAD accounting](../workflows/coad/code/local_method/response_accounting.py) |
| PAAD target selection and tuning | [Selection rules](TARGET_SELECTION.md#paad-v2); [analysis lock](../protocols/paad/ANALYSIS_LOCK.json); [science configuration](../protocols/paad/SCIENCE_CONFIG.json) |
| COAD target selection and tuning | [Selection rules](TARGET_SELECTION.md#coad-v1); [analysis lock](../protocols/coad/ANALYSIS_LOCK.json); [design lock](../protocols/coad/ANALYSIS_DESIGN_LOCK_V1.json); [model addendum](../protocols/coad/MODEL_COMPLETION_ADDENDUM_V1.json) |

The original configurations retain exact seeds, candidate tie-breaking rules,
tuning grids, numerical tolerances and execution settings. See
[Target selection](TARGET_SELECTION.md) for the complete PAAD and COAD ranking
procedures and [Reproducing the experiments](REPRODUCING.md) for required inputs,
environments and execution scope. Source identities are recorded in
[SOURCE_MANIFEST.json](../provenance/SOURCE_MANIFEST.json).

The synthetic checks validate computational procedures. Replaying patient-level
experiments additionally requires the matching patient inputs, frozen models and
recorded state assets described in the reproduction guide.
