# Documentation index

The root [`README.md`](../README.md) gives the current project status.
[`PROJECT_MASTER_HANDOFF.md`](../PROJECT_MASTER_HANDOFF.md) is the self-contained transfer
document to upload when an LLM has no repository, terminal, or neighboring file access.

## Running experiments

- [`JETSON_RUN_GUIDE.md`](JETSON_RUN_GUIDE.md): install, camera checks, GUI setup, session outputs,
  and safe shutdown.
- [`CUSTOM_MATE.md`](CUSTOM_MATE.md): during-mating vibration, after-mating vibration, and
  optogenetic schedules.
- [`OVERNIGHT_RUN.md`](OVERNIGHT_RUN.md): manual-stop sessions, three-hour video rotation, and the
  disk-space guard.
- [`JETSON_TEST.md`](JETSON_TEST.md): short hardware and stimulus-continuity test.

## Biological interpretation

- [`BIOLOGICAL_TAKEAWAYS_PLAIN_LANGUAGE.md`](BIOLOGICAL_TAKEAWAYS_PLAIN_LANGUAGE.md):
  conversational explanation of the ten main biological takeaways and the overall project meaning.
- [`BIOLOGICAL_INTERPRETATION_EVIDENCE_AND_LIMITS.md`](BIOLOGICAL_INTERPRETATION_EVIDENCE_AND_LIMITS.md):
  detailed findings, context-specific habituation framework, individual differences, claim
  boundaries, and experiments needed to separate the remaining explanations.

## Runtime design

- [`ARCHITECTURE.md`](ARCHITECTURE.md): frame flow, mating identity, count rules, and module map.
- [`POST_STIMULUS_FIX.md`](POST_STIMULUS_FIX.md): vibration hard lock, rejoin, and tracker-lineage
  history.
- [`OPTOGENETICS_IMPLEMENTATION_REVIEW.md`](OPTOGENETICS_IMPLEMENTATION_REVIEW.md): complete
  implementation review.
- [`OPTOGENETICS_REVIEW_FINDINGS.md`](OPTOGENETICS_REVIEW_FINDINGS.md): verified light-control
  defects, fixes, and remaining hardware questions.

## Validation and retraining

- [`OV_VIBRATION_DIAGNOSIS.md`](OV_VIBRATION_DIAGNOSIS.md): July 28 analysis of the overnight
  odd/even protocol failures and the reason `NEWEST.pt` was trained.
- [`LOGIC_REPLAY_VALIDATION.md`](LOGIC_REPLAY_VALIDATION.md): historical stimulus and continuity
  replays.
- [`PAIR_TRANSITION_EXPERIMENT.md`](PAIR_TRANSITION_EXPERIMENT.md): optional stale-lineage A/B
  profile. It is off in normal live runs.
- [`SATIETY_5070_VALIDATION.md`](SATIETY_5070_VALIDATION.md): 5070 self-validation workflow.
- [`SAFE_RETRAINING_HARVEST.md`](SAFE_RETRAINING_HARVEST.md): conservative frame harvesting.
- [`DUAL_MODEL_OVERNIGHT_HARVEST.md`](DUAL_MODEL_OVERNIGHT_HARVEST.md): model-specific harvesting
  from three-hour video segments, including a two-minute post-mating negative queue.
- [`SATIETY_TRAINING_SEVEN.md`](SATIETY_TRAINING_SEVEN.md): first seven-video retraining set.
- [`SATIETY8_LATER_DUAL_HARVEST.md`](SATIETY8_LATER_DUAL_HARVEST.md): ten later scored eight-minute
  recordings, with exact duplicate-session mapping and conservative negative eligibility.
