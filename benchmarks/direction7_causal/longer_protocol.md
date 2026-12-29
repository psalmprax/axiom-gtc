# Direction 7 matched longer-training confirmation

The preregistered 600-step pilot has substantially lower compositional
accuracy than prior R37 1200-step training, so test whether causal
contrasts persist at the earlier training horizon. Preserve all pilot
receipts. Same two actual R6 common starting models, original fixed
quantum observable/edge config, both designs and four arms; 1200
attempted updates, batch32, cosine AdamW initial LR0.0015 (R37
schedule), quarter-rate floor. Fresh validation 12-DAG seed41025+panel,
fresh heldout 48-DAG seed41027+panel, matched training order
41120+panel. No heldout selection; same validation-only checkpoint
selection every 100 steps. Exact independent data/label checks,
same architecture-specific contrasts and paired expression-cluster
bootstrap. More training is a separate preregistered follow-up,
not retroactively replacing the pilot. Fixed-weight dose results
still refer to the pilot holdouts only.
