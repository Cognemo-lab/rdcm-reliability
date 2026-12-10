"""Connectivity components — the check-box layer over feature blocks (D32).

A run picks **components**, any combination of three check-boxes —

  - ``ec_offdiag`` — EC off-diagonal (between-ROI directed coupling),
  - ``ec_self``    — EC self-connections,
  - ``fc``         — FC,

and each component expands to the feature blocks that belong to it (every block
in :data:`~bcx_analyze.connectivity.features.BLOCKS` belongs to exactly one,
:data:`BLOCK_COMPONENT`). Ticking several components is only a **batch**: each
block is still assembled and analysed on its own (D14 — own inclusion vector,
own N, own ③ tables; nothing is pooled).

This module is run-level policy — *which* blocks a run analyses — kept apart
from :mod:`~bcx_analyze.connectivity.features` (how *one* block becomes an
``AnalysisDataset``) because every runner and, later, a GUI import it.

Every runner resolves its blocks through :func:`resolve_blocks`:

- ``components=None`` → the runner's ``blocks`` (or its long-standing default
  when ``blocks`` is None) — exactly the pre-D32 behaviour;
- ``components`` set, ``blocks`` None → :func:`blocks_for` (the default blocks
  of the ticked components, ROI-level or grouped);
- both set → ``blocks`` is used as given, but every block must belong to a ticked
  component (a hard error names the stray block).

The D15 **pair blocks** ``ec_asym`` / ``ec_sym`` are never added by ticking a
component (no runner passes ``pair_blocks=True`` to :func:`blocks_for`): name them
in ``blocks``, with ``components`` unset or with ``ec_offdiag`` ticked. An unknown
block name is refused with the list of known blocks
(:func:`~bcx_analyze.connectivity.features.check_block_names`).
"""

from __future__ import annotations

from bcx_analyze.connectivity.features import BLOCKS, PAIR_BLOCKS, WITHIN_BLOCKS

COMPONENTS: dict[str, str] = {
    "ec_offdiag": "EC off-diagonal",
    "ec_self": "EC self-connections",
    "fc": "FC",
}

BLOCK_COMPONENT: dict[str, str] = {
    "ec_offdiag": "ec_offdiag",
    "ec_asym": "ec_offdiag",
    "ec_sym": "ec_offdiag",
    "ec_within": "ec_offdiag",
    "ec_self": "ec_self",
    "ec_self_group": "ec_self",
    "fc": "fc",
    "fc_within": "fc",
}


class ComponentError(ValueError):
    """An unknown component, or a block outside the ticked components."""


def component_of(block: str) -> str:
    """The component a block belongs to (hard error for an unregistered block)."""
    if block not in BLOCK_COMPONENT:
        raise ComponentError(f"block {block!r} belongs to no component; known blocks: {sorted(BLOCK_COMPONENT)}")
    return BLOCK_COMPONENT[block]


def check_components(components) -> tuple[str, ...]:
    """Validate a component selection: non-empty, known names, no duplicates."""
    comps = tuple(components)
    if not comps:
        raise ComponentError("components is empty; tick at least one of " f"{list(COMPONENTS)}")
    unknown = [c for c in comps if c not in COMPONENTS]
    if unknown:
        raise ComponentError(f"unknown component(s) {unknown}; known: {list(COMPONENTS)}")
    if len(set(comps)) != len(comps):
        raise ComponentError(f"components has duplicates: {comps}")
    return comps


def blocks_for(components, *, grouped: bool, pair_blocks: bool = False,
               within: bool = True) -> tuple[str, ...]:
    """The default blocks for the ticked ``components``, in ticked order.

    ROI level (``grouped=False``): ``ec_offdiag`` → ``ec_offdiag`` [+ ``ec_asym``,
    ``ec_sym`` when ``pair_blocks``]; ``ec_self`` → ``ec_self``; ``fc`` → ``fc``.
    Grouped (D13): ``ec_offdiag`` → ``ec_offdiag`` [+ pairs] + ``ec_within``;
    ``ec_self`` → ``ec_self_group``; ``fc`` → ``fc`` + ``fc_within``.
    ``within=False`` drops ``ec_within`` / ``fc_within`` (a runner that cannot
    take them, NBS).
    """
    out: list[str] = []
    for comp in check_components(components):
        if comp == "ec_offdiag":
            out.append("ec_offdiag")
            if pair_blocks:
                out.extend(PAIR_BLOCKS)
            if grouped and within:
                out.append("ec_within")
        elif comp == "ec_self":
            out.append("ec_self_group" if grouped else "ec_self")
        else:                                   # fc
            out.append("fc")
            if grouped and within:
                out.append("fc_within")
    assert all(b in BLOCKS for b in out)
    return tuple(out)


def resolve_blocks(blocks, components, *, grouped: bool, default: tuple[str, ...],
                   within: bool = True) -> tuple[str, ...]:
    """A runner's analysed blocks from ``settings.blocks`` + ``settings.components`` (module docstring).

    ``default`` is the runner's pre-D32 default block list, used when both are
    None. ``within`` is passed to :func:`blocks_for`.
    """
    if components is None:
        return tuple(default if blocks is None else blocks)
    comps = check_components(components)
    if blocks is None:
        return blocks_for(comps, grouped=grouped, within=within)
    blocks = tuple(blocks)
    for b in blocks:
        comp = component_of(b) if b in BLOCKS else None
        if comp is None:
            raise ComponentError(f"unknown block {b!r}; known: {list(BLOCKS)}")
        if comp not in comps:
            raise ComponentError(
                f"block {b!r} belongs to component {comp!r} ({COMPONENTS[comp]}), which is not "
                f"ticked (components={list(comps)}); tick it or drop the block"
            )
    return blocks


def is_grouped_bundle(bundle) -> bool:
    """True when ``bundle`` is D13-grouped (carries ``meta.grouping``)."""
    return "grouping" in (bundle.meta or {})


def run_echo(components, motion: dict) -> dict:
    """The D32 top-level manifest fields: ``components`` + the motion record."""
    return {"components": None if components is None else list(components), **motion}


def component_echo(blocks) -> dict[str, str]:
    """``{block: component}`` for a manifest's per-block echo."""
    return {b: component_of(b) for b in blocks}


__all__ = [
    "COMPONENTS",
    "BLOCK_COMPONENT",
    "ComponentError",
    "blocks_for",
    "check_components",
    "component_echo",
    "component_of",
    "is_grouped_bundle",
    "resolve_blocks",
    "run_echo",
]

assert set(BLOCK_COMPONENT) == set(BLOCKS), "every block in BLOCKS needs a component (D32)"
assert set(WITHIN_BLOCKS) <= set(BLOCKS)
