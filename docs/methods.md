# Methods

## A response discrepancy between labelled cell populations

The population fit estimates how much two species differ in their disease response at the same donor covariate values. Its unit is squared Hellinger distance, from zero to one. The target describes a captured cell from an equally weighted donor. A fixed cell inclusion rule defines the population for every panel and transcript depth. The report gives composition and molecular contributions in the same units, with an interval when state correspondence or molecular support is uncertain.

PopAlign aligns subpopulations and quantifies shifts in abundance and gene expression between samples. singIST evaluates how disease models recapitulate human responses across genes, pathways and cell types. Here the target is a four-arm disease-response contrast. Factoring a labelled joint law gives the additive identity below. We estimate the magnitude of each contribution and its share of the total, with bounds over compatible assignments and separate uncertainty from donor sampling. [PopAlign](https://pmc.ncbi.nlm.nih.gov/articles/PMC7682438/) · [singIST](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014002)

### Joint abundance and the common donor target

Define the captured cohort before choosing the scored genes or molecular draw depth. By default it includes every annotated input cell. An optional precomputed Boolean QC field can restrict the cohort using an independent criterion. Write $n_i$ for the number of included cells in donor-arm $i$, $K_c$ for the native label, and $R_c$ for availability of the depth-$d$ molecular readout. Estimate a measured subprobability law and its missing mass within each state,

$$
J_i^{\rm obs}(k,y)=\frac{1}{n_i}\sum_{c:K_c=k,R_c=1} L_c(y),\qquad
m_i(k)=\frac{1}{n_i}\sum_{c:K_c=k} (1-R_c),\qquad
p_i(k)=\sum_y J_i^{\rm obs}(k,y)+m_i(k).
$$

Here $L_c$ is the cell's distribution over measured transcript histograms. Average these joint quantities across donors in each arm and stratum before conditioning on a state. A donor with ten times as many cells has the same weight in that average. A donor with zero molecular readouts still contributes occupancy. For positive arm-mean state mass $p(k)$, the conditional molecular law contains a measured depth-$d$ part $J^{\rm obs}(k,\cdot)/p(k)$. The remaining mass $m(k)/p(k)$ includes short libraries. Their measured one- and two-transcript outcomes constrain how that mass can be completed. Selection that depends on expression can widen molecular bounds while leaving the occupancy denominator fixed.

Fit a separate arm law at every target covariate combination. This saturated model allows age-dependent and other stratum-specific disease effects in each species. A target table specifies fixed positive weights $w_x$ summing to one. The default gives equal weight to each stratum meeting the donor minimum in all four arms. The fit reports the donor counts and weights of included and excluded strata. An explicitly requested stratum without overlap produces an error. Exact age values can be used, or the analyst can specify common age cut points before estimation. Binning identifies the response at that resolution and assumes comparability of the residual age mix within a bin. Study can enter as a stratum when its labels have a common interpretation. A disease comparison within these strata is associational unless the sampling and confounding assumptions support a causal interpretation.

### Support-preserving transport and exact decomposition

Suppress $x$ and let $u_{s0},u_{s1}$ be a control and case probability law. Apply the following **half-response transport** to both state masses and each supported state's conditional molecular law.

$$
u^*=\tfrac12(u_{A0}+u_{B0}),\qquad
T_A=u^*+\tfrac12(u_{A1}-u_{A0})=\tfrac12(u_{A1}+u_{B0}),\qquad
T_B=\tfrac12(u_{B1}+u_{A0}).
$$

Every endpoint is a convex mixture of arm laws on the declared support. When an arm law is partially measured, each admissible completion gives a feasible endpoint. The one-half factor defines the response scale and gives a common feasible reference for arbitrary absolute changes, including those at zero mass. Changing the response scale changes the estimand. Equal within-stratum changes yield equal endpoints even with different species baselines. For each species, draw the stratum with probability $w_x$, then a labelled state using its transported mass, then a molecular outcome from its transported conditional law. This constructs the two populations being compared. Keeping the stratum label in the estimand prevents effects of opposite sign at different ages from cancelling.

For transported masses $a_k,b_k$ and conditional laws $G_k,H_k$, the labelled joint discrepancy in a stratum is

$$
D_x=H^2(a,b)+\sum_k\sqrt{a_k b_k}\,H^2(G_k,H_k),\qquad
H^2(u,v)=\tfrac12\sum_j(\sqrt{u_j}-\sqrt{v_j})^2.
$$

Grouping the labels by parent type gives a second exact identity. Occupancy equals the distance between type masses plus the sum of within-type subtype distances weighted by the geometric means of the parent masses. The overall distance and every contribution are averaged with the same $w_x$. On identified support the components are nonnegative and sum to the joint distance. Identical conditional expression contributes exactly zero even when occupancies differ. Shared invertible recoding of molecular outcomes preserves Hellinger distance. A change to the assay, panel, count denominator, depth, or a many-to-one recoding can change it.

### Reporting the discrepancy decomposition

For a count assay, scDECODE reports five contributions on the original squared Hellinger scale,

$$
D=O_{\rm type}+O_{\rm subtype\mid type}+M_{\rm mean}+M_{\rm variability}+M_{\rm dependence}.
$$

The two abundance terms come from the labelled state masses. To divide expression within one state and covariate stratum, let $p_y,q_y$ be the transported probabilities of observing transcript histogram $y$ at the declared depth. On their pooled support, set $w_y=(\sqrt{p_y}+\sqrt{q_y})^2$ and $h_y=(\sqrt{p_y}-\sqrt{q_y})/(\sqrt{p_y}+\sqrt{q_y})$. Then $\tfrac12\lVert h\rVert_w^2=H^2(p,q)$. For any feature $f$, the inner product $\langle h,f\rangle_w=E_p[f]-E_q[f]$. In particular, $h$ is orthogonal to the constant function.

Let $L$ contain affine functions of the scored gene counts. Let $A$ contain all additive functions of those counts, of the form $c+\sum_g f_g(y_g)$. Both spaces use the measured histogram support. The pooled normalization category supplies the reference and its count is determined by the depth and the scored counts. Write $P_L$ and $P_A$ for weighted orthogonal projection. The contributions within this state are

| Contribution | Squared Hellinger energy | Biological interpretation at the declared assay depth |
|---|---|---|
| Mean expression | $\tfrac12\lVert P_L h\rVert_w^2$ | Signal captured by differences in gene means. It vanishes exactly when all scored-gene means agree. |
| Within-gene variability and shape | $\tfrac12\lVert P_A h-P_L h\rVert_w^2$ | Additional signal in individual genes' count distributions. A quadratic projection splits this into dispersion and remaining marginal shape, including tail differences at equal mean and variance. |
| Gene–gene dependence, measured as joint interactions | $\tfrac12\lVert h-P_A h\rVert_w^2$ | Signal that requires observing genes jointly. If all single-gene distributions agree, the entire molecular discrepancy falls here. This includes interactions involving three or more genes. |

The three score components are orthogonal, so their energies sum to the full within-state H², including when some outcomes have zero mass. Multiply all three by the same state overlap $\sqrt{a_k b_k}$ and stratum weight $w_x$, then sum. The identity holds for each compatible completion and mapping. A single scored gene determines its entire histogram and has zero dependence energy. At depth one the count indicators span the entire readout, so only the mean component is measurable. Arbitrary recoding preserves the total distance. The biological allocation depends on which coordinates describe individual genes and which transformations preserve the chosen feature spaces. Weighted projection onto additive function spaces has also been used to characterize interactions with dependent inputs. [Hooker (2007)](https://doi.org/10.1198/106186007X237892)

The order assigns mean differences first, remaining single-gene differences second and joint-pattern differences last. These are properties of the measured contrast. For example, take two independent binary gene counts, balance the remainder with the normalization category at depth two, and change both success probabilities from 0.1 to 0.8. The total is 0.5 H². The mean contribution is 0.498305 and the joint contribution is 0.001695, even though both laws factorize. Thus a positive joint contribution alone cannot establish altered biological coupling. Use the signed mean, residual variance and correlation contrasts to investigate specific genes and pairs. A definition restricted to variance and pairwise correlation would leave some full-distribution changes unassigned. [Projection tests](../tests/test_biological_sources.py)

The main table reports magnitudes or bounds over compatible laws, then bounds each percentage using the same mapping and total. Different rows can reach their extrema at different completions. When only part of the count law is observed, the fit propagates conditional probability bounds through the nested projections and incorporates measured one-transcript mean constraints. Simultaneous donor bands likewise bound the projection norms before taking differences of their squares. Broad bounds preserve uncertainty about the allocation. The separate direct intervals for biological components inherit the molecular upper bound and structural zeros. Independent donor splits address plug-in bias for the molecular subtotal on sufficiently observed states. A corresponding correction for the three projection energies remains open. For categorical outcomes without gene-count coordinates only the molecular subtotal is defined.

### Correspondence and incomplete support

Start with independently registered matching labels or use whole discovery donors and conserved anchor orthologs to learn which labels support comparison. For automatic matching, form a bipartite graph within each cell type. By default every edge within the declared centroid-distance cutoff is admissible. An optional numeric `tie_tolerance` restricts the edges to partners within that tolerance of the nearest same-type neighbor at both endpoints. All vertices joined by an admissible edge must have the same common label in any grouping that honors every link. Taking the transitive closure gives the finest common partition under that rule. The connected components are pooled before estimating arm conditionals and transporting the responses. Isolated labels retain species-private mass. The result depends on the independent anchor panel, scaling, and thresholds.

For instance, one coarse label linked to both of two fine labels identifies one common group. Its total abundance and pooled conditional expression can be compared across species. Inside it, each incident edge is a potential fine substate. Allow the share of each native molecular outcome assigned to an edge to vary by species, donor and condition, subject to conservation of each native state and outcome. The optional private assignments give more freedom. This model permits a 90:10 mixture in control and a 10:90 mixture in disease inside the same coarse label.

For an arm $h$, a native state $k$, and a measured molecular outcome $y$, let $x_{hkey}$ be the mass assigned to an admissible fine label $e$. The entries are nonnegative and satisfy $\sum_{e\sim k}x_{hkey}=J_h(k,y)$. These constraints prevent the same cells from being assigned in full to several subtypes. Sum the allocations within each fine label and form the two transported populations. On that same assignment compute total discrepancy, occupancy $O(x)$, its type and within-type components, and molecular discrepancy $M(x)$. For each quantity the report gives bounds and the entire decomposition at each attained endpoint. This lets a reader see how much expression discrepancy accompanies the largest attainable occupancy change. The signed contrast $O(x)-M(x)$ is also available. Stratified targets allow independent assignments in each stratum and use the prespecified weights to combine their values.

Occupancy is convex in the arm state masses. A maximum therefore has a solution that assigns each native occupancy mass in each arm to one incident label. A supporting linear bound and a feasible allocation bracket the minimum. For the signed contrast both terms share allocation variables, including the molecular outcomes within each fine label. The report brackets each extremum with an attained value and an outer bound. Their difference is the remaining numerical uncertainty. A sign that survives the certified outer interval holds across all assignments allowed by the declared graph at the fitted arm laws. [Conditional gradient certificates](https://proceedings.mlr.press/v28/jaggi13.html)

For example, let one species report a single state and the other eight equiprobable subtypes in both conditions. Allocating the coarse species identically in both arms attains zero occupancy discrepancy. The maximizing allocations put the two coarse arms in distinct single subtypes. Each transported endpoint then retains half of the other species’ uniform distribution, giving $H^2=(\sqrt{9/16}-\sqrt{1/16})^2=0.25$. This example has one molecular outcome, so the signed contrast also ranges from zero to 0.25.

For donor inference at finer resolution, Hellinger contraction under pooling transfers a lower bound $L$ on common occupancy to every refinement. Molecular discrepancy need not be monotone because pooling changes the within-state laws used in transport. Since fine occupancy and molecular discrepancy sum to at most one, $2L-1$ lower-bounds the fine signed contrast. Finite-sample bounds can tighten this guarantee using the energies of unambiguous groups and an upper limit on the mass of ambiguous groups. If the fine and common partitions coincide, the signed contrast inherits the common interval. A positive contrast at common resolution can coexist with an unresolved ordering at finer resolution.

The overall refinement decision evaluates every listed fixed map and both supported resolutions of each anchor graph. In the rare-donor analysis it preserves the same prevalence constraints across all groups and target strata before taking the envelope. For each ambiguous parent of mean transported mass $C$, its contribution to the fine signed gap lies between $2O_{\rm parent}-C$ and $C$. Identified single-slot groups retain their own gap bounds. The report requires the fitted, sampling and sensitivity intervals to agree on the sign. Other biological partitions can be examined by supplying their mappings.

Scientists can additionally prespecify fixed stochastic mapping kernels. A fractional split in such a kernel assumes the same assignment probabilities for all conditions and molecular outcomes within the native state. The report names the candidate maps reaching each endpoint. For each candidate it calculates occupancy minus molecular contribution on the same transported populations before taking extrema across candidates. CellHint and OTHarmonizer provide related approaches to identifying hierarchical annotation relationships. Here the grouping determines which response attributions the observed labels can support. [CellHint](https://doi.org/10.1016/j.cell.2023.11.026) · [OTHarmonizer](https://doi.org/10.1093/bioinformatics/btag506)

For wholly unmeasured molecular mass, the known parts of the transported laws give coordinatewise lower constraints. The Hellinger maximum over this unrestricted mass occurs at single-outcome allocations. The minimum is zero when a single law satisfies both lower constraints. Otherwise each optimal law scales the other endpoint's known sublaw subject to its own lower constraints. Short libraries supply additional linear constraints on these completions. At common resolution, coordinate projections of the depth-group polytopes give outer bounds. The anchor refinement optimizer can use the native linear constraints directly when evaluating a fine assignment.

### Transcript sampling and molecular resolution

The population entry point accepts integer UMI counts. Its alphabet consists of selected orthologs and one pooled category of reserved normalization orthologs. For a cell with counts $C_j$ on that alphabet and total $N$, integrate uniformly over draws of $d$ distinct captured transcripts,

$$
L_c(y)=\frac{\prod_j {C_j \choose y_j}}{{N \choose d}},\qquad \sum_j y_j=d.
$$

A cell with $0<N<d$ supplies its state and measured counts. Within each native state and actual library depth $N$, estimate the joint donor-weighted sublaw $q_N$ for $k=\min(N,2)$ transcripts. For each possible depth-$d$ sublaw $z_N$, let $K_{d,k}$ be the hypergeometric thinning matrix. Impose $z_N\geq 0$ and $z_N K_{d,k}=q_N$. These equations conserve the group's mass. They allow expression to depend on library depth because each group has its own $z_N$. A cell with zero panel-plus-reference counts supplies only its state. Deeper extensions describe a hypothetical exchangeable readout within the same group. Under conditionally multinomial, gene-unbiased capture, the target is a mixture of depth-$d$ multinomials from cell-specific relative compositions. Absolute transcript abundance and gene-specific capture effects remain outside that target.

Some empirical pair histograms have no exact deeper extension. For example, a pair containing one transcript of each of two genes in every cell cannot be the uniform two-draw thinning of any three-transcript histogram law. The fit reports the observed pair histogram and flags the incompatibility. Its deeper sensitivity analysis retains the measured one-transcript constraints. Exact low-depth observations, constraints used in an extension, and the uncertainty of estimated donor laws have different interpretations.

Under exchangeable thinning, the common-resolution molecular discrepancy satisfies $M_d\geq M_k$ for every retained lower depth $k$. Simultaneous finite-sample donor bounds for $O$ and $M_k$ give an upper bound $O_{\rm hi}-M_{k,\rm lo}$ on the deep signed contrast. This is a separate confidence family under the thinning assumption. The main donor safeguard permits unrestricted completions. In the pure two-UMI experiment with 100 paired donors per species, the unrestricted finite-sample interval for $O-M_3$ was [−1, 0]. Using the measured marginals gave a 95% interval of [−1, −0.4598] under exchangeable thinning.

Donor-state diagnostics include the eligible cell count, histogram probabilities and their cell-sampling standard errors. Within-cell factorial pairs estimate the latent second moments. Products from distinct cells estimate the product of first moments. Their difference estimates residual biological covariance under the sampling model. The report also gives the mean-dependent sampling covariance of a normalized depth-$d$ draw, residual dispersion scaled by the Bernoulli variance ceiling, correlations, and cell jackknife standard errors. Sparse data can produce negative corrected variances or undefined correlations. The transported histograms also yield signed endpoint differences in factorial second moments, residual covariance, dispersion, and correlation. Undefined correlations appear as null while the histogram still contributes to distance.

The secondary transcript-resolution diagnostic thins the transported outcome to one and two transcripts and gives distances $D_1$ and $D_2$. Hellinger contraction under a common random thinning gives three nonnegative molecular contributions, $D_1$, $D_2-D_1$, and $D_d-D_2$, with the same state-overlap weight. The first uses mean transcript proportions. The next two measure the extra distinction available from paired and higher-order observations. More observations can distinguish two different means better even when their covariance structures are similar. When first and second factorial moments coincide, all remaining molecular discrepancy belongs to the higher-order contribution. Depth three or greater is necessary to measure it. The outcome space grows combinatorially with panel size and depth. The fit reports its dimension and checks the configured limit before allocation.

Memento motivates modelling transcript sampling, residual variability and dependence. waddR motivates checking differences throughout a distribution. The depth-resolved Hellinger quantities above use a different measurement and loss. [Memento](https://pmc.ncbi.nlm.nih.gov/articles/PMC11556465/) · [waddR](https://academic.oup.com/bioinformatics/article/37/19/3204/6207964)

### Donor uncertainty, equality and bias

An additional contrast compares occupancy $O$ with molecular discrepancy $M$ at the supported common resolution. For each mapping form signed vectors $u$ and $v$ by stacking, over strata and states, the square-root occupancy differences and the square-root conditional expression differences. Scale each coordinate by $\sqrt{w_x/2}$, and each molecular coordinate also by $(a_k b_k)^{1/4}$. With complete readout these give $O=\|u\|^2$ and $M=\|v\|^2$. The estimated signed contrast is positive when occupancy contributes more. With incomplete readout the observed molecular sublaws define the measured coordinates, and the unmeasured mass enlarges the interval.

Linearize the signed vectors on well-replicated support using the centered joint law of each donor-arm. A single Gaussian multiplier per independent species-donor pair perturbs the full row wherever that donor appears. This preserves the dependencies among probabilities that sum to one, among strata, between conditions in a paired design, and across proposed maps. Use 64 independent pilot draws to estimate the block scales and 499 additional, shared draws to calibrate a joint Euclidean radius, marginal radii for $u$ and $v$, and a bound on the mass ratios used for missing expression. Within each map, minimize and maximize $\|u'\|^2-\|v'\|^2$ over the joint ball and marginal radius constraints. Then take the outer endpoints across maps. Applying the square after constructing the vector region includes the case $u=v=0$, where a first-order approximation to the squared distance itself degenerates.

Poorly replicated states contribute a bounded residual. A one-sided binary-KL concentration bound on their combined donor mass accounts for the largest weight of an independent donor, the choice of sparse states and the family of mappings. The unmeasured fraction in the regular molecular states also has a donor upper limit, including when the sample happens to have no missing readouts. The primary interval has pointwise asymptotic coverage for a fixed finite dictionary, maps and strata, independent donor clusters, and increasing, comparable arm sizes. It can remain wide with sparse expression or many private states. Fewer than eight donors in any target arm and stratum, insufficient multiplier tail draws, or a map with no replicated regular variation trigger finite-sample fallback. The report records the coverage regime for each map.

The separate finite-sample analysis intersects binary-KL Hoeffding and empirical Bernstein intervals on bounded donor joint probabilities, subtype fractions and type fractions, with multiplicity control over coordinates, strata, arms and maps. It enforces simplex constraints, propagates the region through transport, and takes the envelope over maps. This distribution-free region can be substantially wider. Its source orderings and direct-contrast orderings are labelled separately in the output. Both analyses condition on the measurement dictionary, correspondence family, and covariate design. [Empirical Bernstein bounds](https://arxiv.org/abs/0907.3740)

Well-sampled cell states can still come from a small set of similar donors. Group donors by their observed pattern of arms and target strata. For $n$ independent donors in a pattern, a prespecified, detectable exceptional class of prevalence $\epsilon$ goes entirely undetected with probability $(1-\epsilon)^n$. With zero detections its one-sided upper limit is $1-\alpha^{1/n}$. Across independent patterns, use the joint region $\prod_p(1-\epsilon_p)^{n_p}\geq\alpha$ and an outer cover for numerical propagation. The same donor's repeated observations count once. For eight donors, the 95% upper limit for one pattern is 0.312, so absence of a class with prevalence 0.20 is compatible with the observations.

Hold the ordinary donor trajectories at their empirical distribution. Within each pattern, replace up to that prevalence with arbitrary joint state–expression profiles. One membership indicator applies to all paired observations of an exceptional donor. The report gives an outer interval across the declared maps, and a concrete sign-reversing replacement when the search finds one. This sensitivity calculation is conditional on the ordinary profiles and the zero-detection scenario. A distribution-free donor region separately protects against arbitrary heterogeneity. At common resolution `dominant_source` requires the direct interval, the finite-sample interval and the exceptional-profile envelope to support the same sign. The nominal direct-interval sign is available separately. Both disagreement and insufficient precision leave the guarded ordering unresolved.

A registered biological state with zero observed cells retains a positive upper occupancy limit. An explicitly declared design-empty bookkeeping slot has exact zero mass. The opposite side of a private mapping column is also structurally empty under that map. Zero cells alone cannot establish biological absence. An inferred annotation list from the same estimation data cannot support an unconditional claim about never-observed states.

Squaring noisy response vectors tends to inflate energy. Repeated independent donor splits form a signed cross-product for each source, keeping a donor's paired observations in the same fold. This removes the squared noise from comparing a vector to itself. Conditional estimation, sparse support and nonlinear square roots can still bias a split vector. Signed estimates can be negative and can be unavailable for a state missing in one fold. The per-state results retain information from the other states. The report uses the simultaneous intervals for comparisons of sources with different precision. scDist treats distance-estimation bias as part of its estimator for perturbations between condition means. [scDist](https://pmc.ncbi.nlm.nih.gov/articles/PMC11366752/)

The separate cell-resampling diagnostic holds the sampled donors and mappings fixed. It resamples captured cells together with their state, molecular availability and observed count law, recalculates the donor joint laws, and propagates them through transport and attribution. It reports a standard error for each identification endpoint and each estimable signed moment contrast. A moment contrast that becomes undefined in a resample has no reported standard error, and its valid-draw count is returned. This empirical diagnostic cannot discover an unseen state. A donor with one captured cell has degenerate empirical resamples and is flagged in QC.

### Synthetic validation

In a fully measured two-gene example, three states isolate a mean shift, a dispersion change at equal means, and a joint-pattern change at identical gene marginals. Each state has conditional H² of 0.2. After weighting by state overlap, mean expression contributes 0.06000 H², variability 0.05477 and dependence 0.07746. Type abundance contributes 0.02109 and subtype abundance within types 0.01775. The five terms sum to 0.23107 H² before rounding. We checked each against the analytic value from the generating count laws. [Validation script](../experiments/population_validation.py)

With the same age-dependent response in both species and different sampled age mixes, the noiseless total discrepancy was 0.01618 before standardization and numerically zero at the common target. A pure composition change gave occupancy 0.02020 and molecular discrepancy zero. In the coarse-versus-fine 90:10 reversal, the supported common-group occupancy discrepancy is zero. Assuming the coarse state always splits equally gives 0.08348. Its admissible finer occupancy range is [0, 0.56411], which includes a zero-discrepancy allocation that follows the changing mixture.

In 128 raw-count simulations at equality, each species-arm had 16 donors but only four in its minority age stratum. Cell yields and UMI depths differed by species. Mean standardized plug-in energy was 0.00214 and mean signed split energy was −0.00010 (Monte Carlo SE 0.00012). The simultaneous regions included zero in all 128 replicates. Every total interval covered the full [0,1] range, so this design could not rank the sources.

In the depth-selection example, restricting to cells with three measured transcripts would change the first species' disease subtype fraction from 0.500 to 0.333. Captured-cell abundance stays at 0.500 in all four arms at both depths. At depth two the molecular distance is 0.0040. At depth three the shallow mixed-pair subgroup is incompatible with exact thinning. Retaining its first moment gives an outer interval of [0.0104, 0.0670]. In the all-target versus all-reference two-UMI experiment, the one-transcript discrepancy is exactly 1 at both requested depths. For a binomial pair distribution with target probability 0.5 versus an all-reference law, the cumulative distances are 0.2929 at depth one and 0.5000 at depth two. The depth-three distance can range from 0.5 to 1 while respecting both observations.

A separate raw-count simulation held latent expression constant across cells within each arm and changed only the arm means. Its three measured molecular depth increments were 0.2005, 0.1602 and 0.1280, close to their theoretical values of 0.200, 0.160 and 0.128. All three increments can reflect the same mean shift.

A second one-gene simulation used heterogeneous donors, depths guaranteed to reach three and a registered state with true mass 0.0002. The true total distance was 0.352 and the occupancy-minus-molecular contrast was −0.197. Both the direct total and signed-contrast intervals covered their respective truths in all 48 replicates at each sample size. The table gives median widths of nominal 95% intervals. The last column counts intervals whose upper endpoint for the contrast was negative.

| Donors per species-arm | Direct total width | Finite-sample total width | Direct contrast width | Nominal molecular ordering |
|---:|---:|---:|---:|---:|
| 20 | 0.279 | 1.000 | 0.377 | 34/48 |
| 100 | 0.095 | 1.000 | 0.117 | 48/48 |
| 500 | 0.037 | 0.938 | 0.040 | 48/48 |

In the paired experiment, one species used a coarse label and the other split it into two. The anchors supported two common groups overall. With 20 donors per species measured in both conditions and a true occupancy excess of 0.140, the direct contrast had median endpoints [0.092, 0.191]. All 48 nominal intervals included the truth and had a positive lower endpoint. In the matched equality design all 48 included zero. Forty-eight successes in 48 independent replicates give a binomial 95% interval of [0.926, 1.000] for the simulation probability. The guarded source decision was unresolved throughout this experiment and the rare-state benchmark above, including at 500 donors per arm in the latter.

In the exceptional-donor design, 20% of donors in one disease arm had a state fraction of 0.98. Typical donors averaged 0.001. The population occupancy excess was +0.0092. The probability of observing only ordinary donors in a sample of eight was 0.1678. In one such sample the nominal interval was [−0.0662, −0.0118]. Holding typical donor profiles at their empirical distribution, the nominal molecular ordering survived arbitrary exceptional profiles through 4.79% prevalence per donor pattern. A feasible replacement at 16.47% reversed the sign. The critical prevalence lies between these values under the sensitivity model. The guarded decision was unresolved. Of 128 unconditional simulations, 20 missed the exceptional class and all 20 gave the wrong nominal sign. The guarded procedure abstained in all 128.

In a positive control with two molecular outcomes, two well-matched states had large opposing abundance shifts. A third group containing 2% of cells was pooled in one species and split in the other. At finer resolution, occupancy ranged from 0.59219 to 0.59487 H². The allocation with the largest attained total gave 0.594866 H² from occupancy and 0.000591 H² from expression, adding to 0.595458 H² before rounding. The certified upper bound for total discrepancy was 0.596658. The certified fitted range for occupancy minus molecular discrepancy was [0.589498, 0.594867] rounded outward. Both contrast endpoints had feasible allocations within 0.000010. With 512 paired donors per species the 95% finite-sample interval for the contrast across the declared resolutions was [0.2304, 0.8071], and the exceptional-donor sensitivity envelope also excluded zero. With the first 256 paired donors the finite-sample lower endpoint was −0.0008, leaving the ordering unresolved. These are designed simulations with small panels.

In the bundled synthetic two-gene example, all 7,168 captured cells met the chosen depth. The fitted total ranged from 0.01796 to 0.04171 H² across completions of expression in private states. Type abundance contributed 0.00436 and subtype abundance within types contributed 0.00272, giving 0.00708 H² from occupancy. Within-state expression accounted for the remaining 0.01088–0.03463 H². The fitted occupancy share was 17.0–39.4%. Across the 64 donors, the direct 95% intervals were [0.0016, 0.3669] for total discrepancy and [0.0016, 0.0165] for occupancy. The distribution-free total interval was [0, 1], which leaves donor-level shares unresolved. [Example figure](gallery/methods/population-decomposition.png) · [Numerical results](../results/calibration/population_validation.json)

## Five-source moment fit

The original fit uses moment-coordinate Shapley attribution, including for fractional corrected counts. The earlier case studies and figure bundles in this repository use the following estimand.

### Target estimand and measurement support

Define an arm by species and disease status. For each biological unit and arm,
aggregate captured cells in a common type/subtype dictionary. For type (t) and
subtype (k), the arm summary contains a type probability (p_t), conditional
subtype probability (q_{k|t}), gene means (mu_{tk}), gene log standard
deviations (ell_{tk}), and dependence coordinates (z_{tk}). The estimator
targets a standardized donor summary. Its mixture compositions describe the
captured tissue preparation, which can differ from in situ abundances.

The conditional molecular estimand uses units with enough observed cells in
the subtype. A subtype is eligible when both arms of both species have donor
support. If conditional occupancy is unidentified in a parent type, that type
still contributes composition and its conditional response is constrained to
zero at a common fallback profile. The report lists these types. An unmatched
or unresolved subtype retains its occupancy coordinate and has an undefined
conditional molecular effect.

Normalize count-like measurements with a declared set of reserved background
orthologs and a fixed depth. The count normalizer is disjoint from anchors,
candidate genes and reporter genes. Library protocols, subtype annotation
quality, depth and the set of normalizer genes can all affect the estimand.
Corrected counts may be fractional. Coexpression is the linear association
between normalized expression measurements within donor/subtype, regularized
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

### Reference response and validity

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
and the 25/75 and 75/25 mixtures while holding the metric and subtype embedding
fixed. Equal disease responses on the declared scales produce identical
transported profiles for any shared reference. This property holds even with
large baseline differences. Distinct source responses can cancel in the
observed contrast, so source-vector norms and interactions remain valuable
when the total is weak.

### Feature geometry and attribution

Let $m_{tk}=p_t q_{k|t}$. The feature map stacks $\sqrt{m_{tk}}$ and, for
identifiable subtype features, $\sqrt{m_{tk}}$ times $\mu_{tk}$,
$\ell_{tk}$, and the scored entries of $R_{tk}$. Occupancy uses the
usual Hellinger normalization. Molecular coordinates are scaled by frozen
control-donor standard deviations with an absolute floor, and squared effects
are averaged over the distinct coordinates within each subtype and family.
When occupancy is fixed, the molecular energy in a subtype is proportional to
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

### Subtype emergence and uncertainty

Learn anchor scaling and healthy prototypes from discovery controls. Estimate
acceptance radii from held-out discovery donors. Fit residual prototypes to
discovery cases outside the healthy envelopes of both species, and retain
prototypes whose recurrence exceeds the discovery control-tail rate.
Reciprocal, distance-qualified matches receive shared labels. One-sided and
unresolved cells have registered labels and are counted for every arm. The
conservative novelty gate trades sensitivity near the healthy envelope for
specificity. Subtype labels fitted on all atlas cells support exploratory analyses.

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

### Attribution and reconstruction

For a gene in a supported cell type and subtype, define the response in each
species as its fitted disease mean minus its fitted control mean. Rank
gene–subtype pairs by the absolute difference between these two signed responses.
The variability ranking uses the change in within-subtype log standard deviation
on a separate scale. Captured fractions enter neither ranking. A gene can
appear in several subtypes with different signs. Rankings summarize effect
size and can be unstable when few independent donors support an arm.

An individual gene owns its mean and variability coordinates. Correlation
energy is divided across both endpoints for gene-level accounting, and a panel
retains the whole edge only when both endpoints are selected. Structural
occupancy has no gene owner. This accounting uses mass-weighted coordinates
and answers how each source contributes to the tissue contrast. Coverage
for a user-supplied gene set describes how much of this contrast its
coordinates retain.

Reconstruction uses a different measurement. Split cells within donor,
condition and subtype before computing features. Panel features are measured in
one aliquot and the targets are molecular summaries of separate, prespecified
reporter modules in the other aliquot. The ridge model predicts reporter
residuals conditional on a discovery-trained species-by-condition and covariate
design. Using the same held-out reporter occupancy and discovery-frozen
reference, recompute observed and predicted reporter Shapley vectors. Compare
weighted errors against the design-only predictor and resample the matched
validation records by biological unit. Any statistical advantage from
correlated proxies remains a reconstruction result. It does not add to direct
coordinate coverage.
