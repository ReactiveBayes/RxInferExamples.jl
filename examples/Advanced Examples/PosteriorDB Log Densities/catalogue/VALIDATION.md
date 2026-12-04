# Native-model validation status

The catalogue contains 100 posterior entries and 79 native RxInfer model bodies,
one per distinct Stan program. The benchmark includes three additional
mixture/simplex entries: 103 posterior entries and 82 model bodies in total.

The current source is `ccb2d7f5cb3ca48f9275ee1724df1e7dfc77f557`. Its adapters
use current Wren outcome names (`partyid7` and `kid_score`); this name correction
does not change the statistical model bodies.

All model groups have now been checked on the same RxInfer 6.2.9 revision,
`1c5889289f5ee2a50103d5790871363300c79554`:

| Candidate and checked group | Registered Enzyme | Dogfood Enzyme |
| --- | ---: | ---: |
| `1c588928`: other catalogue entries | 92 / 92 | 92 / 92 |
| `1c588928`: eight NES datasets | 8 / 8 | 8 / 8 |
| `1c588928`: two horseshoe datasets | 2 / 2 | 2 / 2 |
| `1c588928`: ARMA(1,1) | 1 / 1 | First-gradient timeout at 900 seconds |

On this revision, **103 / 103 benchmark entries have four-point
passes on registered Enzyme and 102 / 103 on dogfood**. The corresponding
100-entry public subset is **100 / 100 and 99 / 100**: the three excluded
mixture/simplex entries pass both builds. Dogfood ARMA remains unaccepted because
its first gradient exceeds the bound described below. The consolidated reports
verify identical source, input, verifier and runtime metadata across the groups.

All checks use default evaluation, ordinary first-order ReverseWithPrimal,
Julia 1.13.1 and one BLAS thread. Registered Enzyme is 0.13.221; dogfood
Enzyme.jl is `0e8cd7b8a8715356187c1fe13138c8fce29083fd` (0.13.222) with native
build `fb66e8f3d71e82eebdf7c1a918cf1975a0cf775d`. The largest relative gradient
error in passing entries is 7.41e-14 registered / 1.24e-13 dogfood, below 1e-8;
the largest relative spread of the fixed density offset is 3.63e-14, below
1e-10. Reports retain the exact input and source hashes.

On `1c588928`, all eight dogfood NES datasets pass after allowing for their
first-gradient compilation. The first five take 305–388 seconds elapsed per
model; a follow-up completes the remaining three and all eight current-input
datasets. ARMA passes on registered Enzyme but its dogfood first gradient exceeds
900 seconds. The host was heavily loaded; these are bounded completion outcomes,
not steady-state performance measurements.

The adapter owner reproduced the ARMA outcome using a different native spelling
and an independent reference. The remaining dogfood bound is attributed to
**Enzyme first-gradient compilation**, tracked upstream as
`rxinfer-arma11-d-fd28ab85`. The model, adapter and benchmark Enzyme pins are
retained for acceptance.

Current-Wren input checks separately build specifications for all 60 supported
entries present in the available `d9cb0ee` records. All 12 entries whose outcome
names changed pass four current points on both Enzymes. A source-signature audit covers
the argument keys of all 103 benchmark entries.

Native graph construction and small message-passing controls separately cover
vector means, `vcat`, `getindex`, and fixed Student-t distribution instances.
The latter preserve the original priors while avoiding nested constructors that
RxInfer would interpret as graph nodes. No core or GraphPPL patch is required.
Graph construction alone is not evidence of full density/gradient agreement.

The checks above use the accepted and published adapter revision. The project
requires RxInfer 6.2.9 and pins `1c588928` in its setup recipe and source
declaration. The exact exported-example tests pass on
`1c588928` with both Enzyme builds: 330 representative assertions and 995 binomial
assertions per build. These checks cover the current `ccb2d7f` model source;
the renamed-input checks are also complete as described above.

A fresh environment created by the local-checkout setup route also resolves,
precompiles and passes all 1,325 example assertions with registered Enzyme
0.13.221. A second fresh environment uses the default remote setup route, fetches
the exact public GitHub revision (without a local checkout), and also passes all
1,325 assertions. Its resolved manifest records the full revision and remote URL.

`provenance.json` identifies the exported model-source revision and hashes.
The export uses upstream-pinned Runic 1.10.0 formatting. Historical scalar or
provisional-spelling reports and the withdrawn collection patch are not counted
as acceptance of the rewritten model bodies.
