"""Write eval dataset runs as Langfuse **Experiments**, via OTel span attributes.

Langfuse retires ``POST /dataset-run-items`` on 2026-11-16 (MYS-951), so the
eval tools record a run by marking each case's root span as an experiment item.
All of them write through this one module, so the write contract has a single
home; ``judge_calibration.py`` reads that contract from the other side.

Why raw OTel attributes and not ``Langfuse.run_experiment``: at the pinned SDK
(``langfuse`` 4.15.x) ``run_experiment`` still reaches
``self.api.dataset_run_items.create`` for every dataset-backed item, through
``asyncio.to_thread``. Moving onto it would hide the retired write one layer
down, where a guard over our own source cannot see it.
``tests/unit/test_experiment_run.py`` asserts this against the installed SDK;
when that test fails, revisit the choice. ``propagate_attributes()`` has no
experiment parameter.

Not verified here: in the SDK the experiment id is what the retired write
returned. This module mints the id itself, and only a live run shows whether
the backend joins a self-minted experiment to its dataset.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional

# Spelled out here, not imported from the private ``langfuse._client.attributes``:
# an SDK reorganization would then crash an eval mid-run.
# ``TestAttributeKeysMatchTheSdk`` checks every string against the installed
# SDK, so a rename fails in CI instead.
EXPERIMENT_ID = "langfuse.experiment.id"
EXPERIMENT_NAME = "langfuse.experiment.name"
EXPERIMENT_METADATA = "langfuse.experiment.metadata"
EXPERIMENT_DATASET_ID = "langfuse.experiment.dataset.id"
EXPERIMENT_ITEM_ID = "langfuse.experiment.item.id"
EXPERIMENT_ITEM_METADATA = "langfuse.experiment.item.metadata"
EXPERIMENT_ITEM_ROOT_OBSERVATION_ID = "langfuse.experiment.item.root_observation_id"
EXPERIMENT_DESCRIPTION = "langfuse.experiment.description"
ENVIRONMENT = "langfuse.environment"

# The SDK sets this environment on every experiment item and forces it whenever
# the root-observation attribute is present, so it is part of the shape.
# Consequence: eval traces sit in `sdk-experiment`, and a saved Langfuse view
# filtered on another environment does not show eval runs.
EXPERIMENT_ENVIRONMENT = "sdk-experiment"

# Langfuse observation ids are "16 lowercase hexadecimal characters" (SDK
# docstring for `_create_observation_id`). The experiment id shares that space,
# so a minted one has to match or the backend has every right to refuse it.
_ID_HEX_CHARS = 16

# The scope separator. Hashing joined identifiers without one is ambiguous:
# ``("ab", "c")`` and ``("a", "bc")`` give the same bytes and so the same id.
# ``\x1f`` (ASCII unit separator) cannot occur in a Langfuse id, a dataset name
# or a run name, so the join is injective.
_SCOPE_SEP = "\x1f"


def experiment_id_for_run(
    run_name: str,
    *,
    dataset_id: Optional[str],
    dataset_name: Optional[str],
) -> str:
    """A stable 16-hex experiment id for one run of one dataset.

    Derived, not random: every item of a run must land on the same experiment,
    and a random id is minted per process, so a resumed run would split into
    two experiments.

    Scoped to the dataset, because the run name alone is not an identity. The
    scheduled workflow builds ``eval_run_{YYYYmmdd_HHMMSS}_{version}`` once per
    dataset, so two datasets whose evaluation starts in the same second share a
    run name, and a name-only id would group their items into one experiment.

    No per-execution nonce: two concurrent invocations with the same run name
    and the same dataset still land on one experiment, as they did with the
    retired write. A retry and a concurrent twin pass identical inputs here, so
    only a unique run name could separate them.

    Both scope arguments are required (either value may be None): a default
    would let a call site fall back to the name-only identity silently.
    """
    scope = _SCOPE_SEP.join((dataset_id or "", dataset_name or "", run_name))
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()[:_ID_HEX_CHARS]


def _flatten(prefix: str, values: Optional[Mapping[str, Any]]) -> dict:
    """One OTel attribute per key, values coerced to strings.

    OTel attributes are scalars, so a nested dict cannot be an attribute value.
    The SDK flattens the same way (`{span_key}.{k}`), and the READ side depends
    on that spelling: `judge_calibration.experiment_item_case_id` looks up
    `eval_id` inside the `experiment_item_metadata` group.
    """
    if not values:
        return {}
    flat = {}
    for key, value in values.items():
        if value is None:
            continue
        flat[f"{prefix}.{key}"] = (
            value if isinstance(value, str) else json.dumps(value, default=str)
        )
    return flat


def experiment_item_attributes(
    *,
    run_name: str,
    run_metadata: Optional[Mapping[str, Any]],
    dataset_id: Optional[str],
    dataset_name: Optional[str],
    dataset_item_id: str,
    root_observation_id: str,
    item_metadata: Optional[Mapping[str, Any]] = None,
    run_description: Optional[str] = None,
) -> dict:
    """The full attribute set that makes one root span an experiment item.

    `eval_id` must be in the item metadata. `ExperimentItem` has no
    dataset-item id of its own (its `experiment_item_id` is run-scoped), so
    `judge_calibration.experiment_item_case_id` reads the dataset-item id from
    `experiment_item_metadata` under this exact key and raises when it is
    absent. A span's ordinary `metadata=` lands in trace metadata, a different
    group, where that reader does not look.

    `run_description` is optional while the dataset scope is required. A
    missing scope is invisibly wrong (two datasets merge into one experiment),
    so the signature refuses the call. A missing description is visible: the
    experiment shows in Langfuse with no label. An AST test requires each
    writer to pass it.
    """
    attributes = {
        ENVIRONMENT: EXPERIMENT_ENVIRONMENT,
        EXPERIMENT_ID: experiment_id_for_run(
            run_name, dataset_id=dataset_id, dataset_name=dataset_name
        ),
        EXPERIMENT_NAME: run_name,
        EXPERIMENT_ITEM_ID: dataset_item_id,
        EXPERIMENT_ITEM_ROOT_OBSERVATION_ID: root_observation_id,
    }
    if dataset_id:
        attributes[EXPERIMENT_DATASET_ID] = dataset_id
    if run_description:
        attributes[EXPERIMENT_DESCRIPTION] = run_description
    attributes.update(_flatten(EXPERIMENT_METADATA, run_metadata))
    attributes.update(
        _flatten(
            EXPERIMENT_ITEM_METADATA,
            {**(item_metadata or {}), "eval_id": dataset_item_id},
        )
    )
    return attributes


def link_experiment_item(
    span: Any,
    *,
    run_name: str,
    run_metadata: Optional[Mapping[str, Any]],
    dataset_id: Optional[str],
    dataset_name: Optional[str],
    dataset_item_id: str,
    item_metadata: Optional[Mapping[str, Any]] = None,
    run_description: Optional[str] = None,
) -> dict:
    """Mark `span` as one item of the `run_name` experiment. Returns what it set.

    Call it from each tool's `finally:` block: a case that raised still ran,
    and dropping it from the run would make a failing evalset look smaller
    rather than worse.
    """
    attributes = experiment_item_attributes(
        run_name=run_name,
        run_metadata=run_metadata,
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        dataset_item_id=dataset_item_id,
        root_observation_id=span.id,
        item_metadata=item_metadata,
        run_description=run_description,
    )
    span._otel_span.set_attributes(attributes)
    return attributes
