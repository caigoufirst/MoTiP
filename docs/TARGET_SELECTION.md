# Training-side target selection

The portable numerical checks exercise the actual selection functions. This
document describes their recorded rules; it does not replace the original locks.

## Gastric studies

The gastric perturbation studies use their frozen anchor states and target
roles, including the source state S02 and fixed recipient S19. For the PCP
tissue-edit example, a,b are source-state regions, c is the recipient-state
region, ab is P, ac is C, and bc is P. Eligible patches belong to the registered
original footprint of role a. These anchors are not reselected using IHGC
responses. See `protocols/gastric/identification/protocol/CONFIG.json`, the graph
configuration, and the later internal/external crossed-control configurations.

The initial identification study and the later three-seed crossed experiments
have different scopes. Use the later `internal_crossed` or `external_crossed`
configuration for the four-arm results; do not infer those settings from the
earlier single-seed bridge configuration.

## PAAD V2

Implementation: `workflows/paad/code/target_selection.py::reserve_primary`.

1. Consider eligible training-side compositions with two occurrences of a
   source state and one distinct recipient state, and training contribution
   score greater than 1e-12.
2. Count the six registered contexts: PCC, PCP, PPP, 0CC, 0CP and 0PP.
3. Require at least 20 training patients across at least three TSS groups with
   PCP present and source support of at least `224*224/0.025` pixels. This is a
   sufficient full-patch budget bound; it is not a claim that smaller supports
   can never be edited.
4. Require finite, positive scales for all three identification factors. Use
   training IQR, falling back to population standard deviation when IQR is zero.
5. Form a pool of at most 20 candidates, ranked by decreasing training gross
   contribution, with canonical composition as the tie-breaker.
6. Within that pool, rank by decreasing budget-guaranteed PCP patient coverage,
   then coverage with all three closed backgrounds, then gross contribution,
   then canonical composition.
7. Reserve the first shortlist position for the chosen primary; retain up to
   four distinct entries from the original contribution shortlist.

If no candidate passes, return `no_training_operable_primary` and retain the
secondary shortlist. No held-out response is used to repair that failure.
The V2 rule was developed after the initial PAAD analysis to improve coverage;
its development history is retained in the protocol. It is not described as an
unchanged rule fixed before the first PAAD experiment.

## COAD V1

Implementation:
`workflows/coad/code/local_method/candidate_selection.py::select_training_candidates`.

1. Require a complete, unique patient-by-composition ledger for the supplied
   training IDs, with matching scope, dictionary and coarse-model identities.
   Reject held-out IDs, missing cells, non-finite scores and invalid feasibility
   fields. Missing support is not silently treated as zero.
2. Set the support threshold to `max(10, ceil(0.1*n_training))`.
3. A shortlist candidate must meet training support and have all registered
   closed/open coordinates. A primary also needs a repeated source state, a
   distinct recipient, and measured four-arm operability in at least the
   threshold number of training patients.
4. Four-arm operability includes a nonempty motif mask for every registered
   seed at the maximum budget, a nonempty complete global plateau, valid fixed
   and original runner-up recipients, and the required coordinates.
5. Rank candidates by decreasing mean absolute net score contribution, mean
   sum of absolute component contributions, training support, and finally
   increasing canonical state tuple.
6. Select the highest-ranked eligible primary. Fill up to four remaining seats
   with candidates containing the primary source state first, then other
   candidates, preserving the same ranking within each group.

If no legal primary exists, record `no_legal_training_candidate`; keep at most
five secondary candidates without substituting a held-out selected target.
These are the registered COAD adaptation rules, not a recovered copy of the
PAAD V2 generator.

## Shared constraints

State numbers are learned separately across cancers and are not common tissue
identities. R/L control seeds, motif-mask seeds, budget ceilings and bootstrap
settings are retained in the original configurations. Selection is performed
within the corresponding training scope, then held fixed for held-out edits.
PAAD and COAD are method-extension evaluations with cancer-specific learning,
not applications of the frozen gastric model to a new cancer.
