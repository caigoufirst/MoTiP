# Paper labels and historical identifiers

Historical identifiers remain unchanged inside source code and result keys to
preserve saved-model and result compatibility. Use this mapping in new figures
and documentation.

| Paper label | Historical key | Meaning |
|---|---|---|
| MoTiP | motif-conditioned perturbation framework | Motif-conditioned Virtual Tissue Perturbation |
| MF | M19 | Motif-selected locations, fixed recipient |
| MR | Mnext | Motif-selected locations, original runner-up recipient |
| GF | W19 | Global-channel-selected locations, fixed recipient |
| GR | W | Global-channel-selected locations, original runner-up recipient |
| G, in identification comparisons | W-ID / W | Global-channel reference design |
| M-ID | M-ID | Complementary MoTiP design for known-rule identification |
| R / L | R-edge / L-edge, or R / L | Random / spatially matched edge-selection controls |
| Nine-type motif model | OLD9 | Historical model configuration |
| Extended 16-type motif model | EXT16 | Historical model configuration |
| Closed-triangle model | TRI_COMPOSITION110 | Historical model configuration |
| Closure-complete model | CLOSURE_FULL111 / FULL | Historical model configuration |

`M19` means the fixed S19 recipient in the gastric experiment; it is not motif
number 19. For PAAD/COAD, read the recorded source and recipient states rather
than assigning the gastric state identities to them.

Events denote recorded deaths, not censoring. The area-efficiency difference
ΔE is dimensionless; differences in identification percentages are percentage
points (pp). A risk-response threshold of 0.1 pp is 0.001 in probability units.

Complete response accounting decomposes the additive score change Δη using all
affected fitted coordinates. It does not add probability changes linearly and
does not establish biological causality. The target term refers to registered
target feature coordinates; other inputs can include additional motifs,
composition, regional or global features, depending on the fitted model.

The global-channel reference and the crossed controls are not the Cancer Cell
paper's manually selected interactive-region interface. The current experiments
do not establish superiority over every possible local-region editing rule.
