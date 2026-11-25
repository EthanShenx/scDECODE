# Methods

## Target estimand and measurement support

Define an arm by species and disease status. For each biological unit and arm,
aggregate captured cells in a common type/state dictionary. For type (t) and
state (k), the arm summary contains a type probability (p_t), conditional
state probability (q_{k|t}), gene means (mu_{tk}), gene log standard
deviations (ell_{tk}), and dependence coordinates (z_{tk}). The estimator
targets a standardized donor summary. Its mixture compositions describe the
captured tissue preparation, which can differ from in situ abundances.

The conditional molecular estimand uses units with enough observed cells in
the state. A state is eligible when both arms of both species have donor
support. If conditional occupancy is unidentified in a parent type, that type
still contributes composition and its conditional response is constrained to
zero at a common fallback profile. The report lists these types. An unmatched
or unresolved state retains its occupancy coordinate and has an undefined
conditional molecular effect.

Normalize count-like measurements with a declared set of reserved background
orthologs and a fixed depth. The count normalizer is disjoint from anchors,
candidate genes and reporter genes. Library protocols, state annotation
quality, depth and the set of normalizer genes can all affect the estimand.
Corrected counts may be fractional. Coexpression is the linear association
between normalized expression measurements within donor/state, regularized
toward identity. It can reflect hidden mixtures and technical variability.

Within species the adjustment uses donor-arm rows and a linear model with
study and eligible age, sex or technical covariates. Estimate both arm
predictions at the same observed covariate mix. Restrict categorical covariates
to shared levels, numeric covariates to observed range overlap, and studies to
ones with both arms. Require rank and residual degrees of freedom. OLS may
use signed standardization weights, so extreme extrapolation weights cause
abstention. Project the adjusted probability vectors to the simplex.
Repeated measurements from the same donor are clustered together. This
adjustment still assumes adequately specified common slopes and comparable
measurement within study.

## Reference response and validity

For a probability vector, transport disease minus control via
$P_{\Delta}(p^* + p_1-p_0)$, where $P_{\Delta}$ is Euclidean projection
onto the unit simplex. This map is nonexpansive and fixes feasible
probabilities. Given a unit-sum proposed vector, projection leaves an entry
at zero if it was already zero and never needs to add pseudomass. Report the
projection displacement because a boundary can attenuate or redistribute an
absolute response. Smoothed log-ratio transport is a sensitivity estimator
for interior support. Its response-scale null differs from the absolute null.

Conditional means and log standard deviations have additive shifts on their
declared scales. Within a dependence module, encode a shrunken positive-
definite Pearson correlation matrix as the strict lower triangle of its
matrix logarithm. The inverse solves for the diagonal of the matrix logarithm
so that the matrix exponential has diagonal one. For any finite chart point
the exact inverse is a valid correlation matrix. Form covariance as
$D R D$ with $D=\mathrm{diag}(\exp \ell)$. Variability and dependence
can therefore be swapped independently and the hybrid covariance stays
positive definite. The implementation declares numerical range or inversion
failures explicitly. Disjoint modules bound eigendecomposition costs and yield
a block-diagonal working covariance. Between-module correlations remain
outside the dependence target.

Elementwise Fisher transport clears the two-gene validity constraint but can
fail for three or more genes. Starting from three reference correlations of
0.7 and applying a control-to-disease change from 0 to −0.8 on one edge
alone gives a determinant near −0.254. A Cholesky chart stays valid, but its
coordinates depend on gene order. The generalized Fisher chart has neither
of these problems. The reported features are back-transformed Pearson
coordinates, which preserves clear gene ownership.

The default common reference is the species-balanced mean of the standardized
control profiles in their declared charts. Compare both control endpoints
and the 25/75 and 75/25 mixtures while holding the metric and state embedding
fixed. Equal disease responses on the declared scales produce identical
transported profiles for any shared reference. This property holds even with
large baseline differences. Distinct source responses can cancel in the
observed contrast, so source-vector norms and interactions remain valuable
when the total is weak.

## Feature geometry and attribution

Let $m_{tk}=p_t q_{k|t}$. The feature map stacks $\sqrt{m_{tk}}$ and, for
identifiable state features, $\sqrt{m_{tk}}$ times $\mu_{tk}$,
$\ell_{tk}$, and the scored entries of $R_{tk}$. Occupancy uses the
usual Hellinger normalization. Molecular coordinates are scaled by frozen
control-donor standard deviations with an absolute floor, and squared effects
are averaged over the distinct coordinates within each state and family.
When occupancy is fixed, the molecular energy in a state is proportional to
its mass. The default family weights are 1/3 each for occupancy, mean, and
second order. Variability and dependence each receive half the second-order
weight. If no edges are scored, variability receives the entire second-order
allocation. Edge masks change which entries are scored while retaining a valid
full module matrix. The weight choices define the scientific loss and are
varied in sensitivity analyses.

Let $d$ be the weighted feature difference. For each of the 32 hybrids,
choose the source response from one species and apply it to the same reference.
Let $\phi_j$ be the vector Shapley attribution for source $j$. Then
$\sum_j \phi_j=d$ and $\sum_j \langle \phi_j,d\rangle=\lVert d\rVert^2$.
The signed inner products may be negative. Both $d$ and $\phi_j$ change
sign when species order is reversed, which leaves the scalar shares unchanged.
Mixed finite differences averaged over complementary factors quantify factorial
interactions. Pairwise energy cross terms and source norms provide a separate
exact closure check. These substitutions are on fitted summaries and support
statistical attribution.

For a nonempty source set $J$, let $M_J$ be its mixed finite difference
averaged over all nonmember choices. In the centered factorial expansion
of the 32 hybrids, each such coefficient is $2^{-|J|}M_J$. Subtracting
the two opposite endpoints cancels the even orders. Vector Shapley
averaging assigns each surviving odd-order term equally to its members,
so $\phi_j=\sum_{J\ni j,\ |J|\ \mathrm{odd}}2^{1-|J|}M_J/|J|$.
Tests compare this expression with all 120 sequential replacement paths.

## State emergence and uncertainty

Learn anchor scaling and healthy prototypes from discovery controls. Estimate
acceptance radii from held-out discovery donors. Fit residual prototypes to
discovery cases outside the healthy envelopes of both species, and retain
prototypes whose recurrence exceeds the discovery control-tail rate.
Reciprocal, distance-qualified matches receive shared labels. One-sided and
unresolved cells have registered labels and are counted for every arm. The
conservative novelty gate trades sensitivity near the healthy envelope for
specificity. State labels fitted on all atlas cells support exploratory analyses.

Report detection and enrichment as separate outcomes. An all-zero arm with
$n$ independent adequately sampled donors has conservative one-sided upper
bound $1-\alpha^{1/n}$ on mean captured occupancy. Nonzero finite-sample
intervals use bounded donor fractions and multiplicity adjustment. The
occupancy bounds alone do not establish biological absence in the tissue.

For interior contrasts, resample biological units by species, study and pairing
pattern. Use centered vector distances for the global test and map a confidence
radius to a squared-energy interval. Signed-source intervals are pointwise
bootstrap summaries. At projected boundaries, report occupancy bounds and
descriptive source estimates. Default confirmatory inference requires at least
twelve units per arm in all contributing estimation strata, motivated by the
included balanced null simulation. Small adjusted or highly unbalanced clinical
studies may need more.

## Attribution and reconstruction

An individual gene owns its mean and variability coordinates. Correlation
energy is divided across both endpoints for gene-level accounting, and a panel
retains the whole edge only when both endpoints are selected. Structural
occupancy has no gene owner. The direct subset solver uses binary gene and edge
variables to minimize size at a fixed molecular coverage threshold. A
certificate applies to the stated candidate set, target, and metric.

Reconstruction uses a different measurement. Split cells within donor,
condition and state before computing features. Panel features are measured in
one aliquot and the targets are molecular summaries of separate, prespecified
reporter modules in the other aliquot. The ridge model predicts reporter
residuals conditional on a discovery-trained species-by-condition and covariate
design. Using the same held-out reporter occupancy and discovery-frozen
reference, recompute observed and predicted reporter Shapley vectors. Compare
weighted errors against the design-only predictor and resample the matched
validation records by biological unit. Any statistical advantage from
correlated proxies remains a reconstruction result. It does not add to direct
coordinate coverage.
