# Native-model validation status

The catalogue contains 100 posterior entries and 79 native RxInfer model bodies,
one per distinct Stan program. The benchmark includes three additional
mixture/simplex entries: 103 posterior entries and 82 model bodies in total.

The current source is `ccb2d7f5cb3ca48f9275ee1724df1e7dfc77f557`. Its adapters
use current Wren outcome names (`partyid7` and `kid_score`); this name correction
does not change the statistical model bodies.

The current-model checks span two local RxInfer 6.2.9 candidates:

| Candidate and checked group | Registered Enzyme | Dogfood Enzyme |
| --- | ---: | ---: |
| `1f183d20`: initial full-catalogue groups | 92 / 103 benchmark entries | 92 / 103 |
| `1c588928`: eight NES datasets | 8 / 8 | 5 / 8; group limit reached at NES1992 |
| `1c588928`: two horseshoe datasets | 2 / 2 | 2 / 2 |
| `1c588928`: ARMA(1,1) | 1 / 1 | First-gradient timeout at 900 seconds |

Across these recorded candidates, **103 / 103 benchmark entries have four-point
passes on registered Enzyme and 99 / 103 on dogfood**. The corresponding
100-entry public subset is **100 / 100 and 96 / 100**: the three excluded
mixture/simplex entries passed the initial candidate. These cumulative counts
are not a complete acceptance run on one final backend revision.

All checks use default evaluation, ordinary first-order ReverseWithPrimal,
Julia 1.13.1 and one BLAS thread. Registered Enzyme is 0.13.221; dogfood
Enzyme.jl is `0e8cd7b8a8715356187c1fe13138c8fce29083fd` (0.13.222) with native
build `fb66e8f3d71e82eebdf7c1a918cf1975a0cf775d`. The largest relative gradient
error in passing entries is 7.41e-14 registered / 1.24e-13 dogfood, below 1e-8;
the largest relative spread of the fixed density offset is 3.63e-14, below
1e-10. Reports retain the exact input and source hashes.

On `1c588928`, a longer check passes the five dogfood NES datasets from 1972
through 1988. Their first gradients finish after 305–388 seconds elapsed per
model. The 1800-second group limit then expires at NES1992; the last two years
are unattempted. ARMA passes on registered Enzyme but its dogfood first gradient
exceeds 900 seconds. The host was heavily loaded; these are bounded completion
outcomes, not steady-state performance measurements. The adapter owner has the
exact cases. The remaining NES checks and final consolidated acceptance are
pending.

The adapter owner reproduced the ARMA outcome using a different native spelling
and an independent reference. The remaining dogfood bound is attributed to
**Enzyme first-gradient compilation**, tracked upstream as
`rxinfer-arma11-d-fd28ab85`. The model, adapter and benchmark Enzyme pins are
retained for acceptance.

Current-Wren input checks separately build specifications for all 60 supported
entries present in the available `d9cb0ee` records. All 12 entries whose outcome
names changed pass four current points on registered Enzyme; the four kidscore
entries pass on dogfood before the NES timeout. A source-signature audit covers
the argument keys of all 103 benchmark entries.

Native graph construction and small message-passing controls separately cover
vector means, `vcat`, `getindex`, and fixed Student-t distribution instances.
The latter preserve the original priors while avoiding nested constructors that
RxInfer would interpret as graph nodes. No core or GraphPPL patch is required.
Graph construction alone is not evidence of full density/gradient agreement.

The checks above use a local adapter candidate that is not yet a published
setup pin. `setup.jl` still names the previous public 6.2.6 baseline; it cannot
evaluate this entire catalogue. Pass a reviewed local RxInfer checkout to
`setup.jl` to test that candidate. The representative exported-example checks passed on that candidate with both
Enzyme builds: 330 representative assertions and 995 binomial assertions per
build. These checks cover source49da50a; the subsequent outcome-name adapter
correction affects other entries, whose separate current-input checks are
described above. Publication remains pending.

`provenance.json` identifies the exported model-source revision and hashes.
The export uses upstream-pinned Runic 1.10.0 formatting. Historical scalar or
provisional-spelling reports and the withdrawn collection patch are not counted
as acceptance of the rewritten model bodies.
