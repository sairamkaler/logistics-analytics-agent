"""Text views of evidence for LLM prompts."""
from __future__ import annotations

from .schemas import Evidence


def render_evidence(evidence: list[Evidence], *, per_item: int = 2500, total: int = 12000, numbered: bool = True) -> str:
    """Render evidence as text blocks within per-item and total size budgets.

    [En] marks the 1-based position in `evidence`, which is what citations map back to.
    The "E" keeps citations apart from bracketed numbers in the content itself, like [2024] or items[3].

    Args:
        evidence: Items to render, in citation order.
        per_item: Max characters of one item's content; longer content is cut and marked "…[cut]".
        total: Character budget for all blocks; rendering stops at the first block that would exceed it.
        numbered: Whether to prefix each block with its [En] marker.

    Returns:
        The blocks joined by blank lines, ending with a "... N more evidence items not shown"
        line if the budget ran out, or "(none)" when `evidence` is empty.
    """
    if not evidence:
        return "(none)"

    blocks: list[str] = []
    chars_used = 0
    for position, item in enumerate(evidence, start=1):
        # Cap each item's body; the marker means *this function* cut it.
        if len(item.content) > per_item:
            body = item.content[:per_item] + " …[cut]"
        else:
            body = item.content

        # Header: source first, then the upstream-truncation flag, then the citation number in front.
        header = f"({item.source_type}: {item.provenance})"
        if item.truncated:
            header += " TRUNCATED"  # the SQL server cut these rows at its row limit
        if numbered:
            header = f"[E{position}] {header}"

        block = f"{header}\n{body}"

        # Stop at the first block that would exceed the budget; later, smaller blocks are not tried,
        # so the [En] numbers shown always run 1..k without gaps.
        # Note: the "\n\n" separators and this overflow line are not counted against `total`.
        if chars_used + len(block) > total:
            items_left = len(evidence) - position + 1  # +1 counts the block being skipped
            blocks.append(f"... {items_left} more evidence items not shown")
            break

        blocks.append(block)
        chars_used += len(block)

    return "\n\n".join(blocks)


def one_line(text: str, limit: int = 160) -> str:
    """Collapse text to a single line and cap it at `limit` characters, for logs and short previews."""
    text = " ".join(text.split())  # turn newlines, tabs and repeated spaces into single spaces
    return text if len(text) <= limit else text[:limit - 1] + "…"  # the ellipsis counts toward the cap