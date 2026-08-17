# Week-3 protocol manifests

The final protocol uses two isolated manifests:

- `inference_study_v1.json` for goal-independent resolution;
- `evaluation_study_v1.json` for post-hoc gold/Oracle evaluation and plan
  replay.

`environment_v1.json`, `resolver_config_v1.json`, `category_roles_v1.json`,
the three files under `context/`, and the two environment lock files are
hash-bound by those studies.

`study_v1.json` is an earlier mixed-study draft retained only for provenance.
It must not be passed to the resolver or used to report `formal_v2` results.
