"""Text labels of the DC-SBM blocks (Section 3.4 for the 101st Senate, Section 3.5.2 for the 114th Senate).

Blocks are named B1, B2, ... in order of increasing mean positional extremity of their members. ``BLOCK_LABELS[congress][k - 1]``
is the label of block B{k}. The 101st Senate is described with K = 6 blocks and the 114th with K = 5 blocks.
"""
BLOCK_LABELS = {
    101: ["Southern Democrats", "Moderate Republicans", "Moderate Democrats",
          "Center-right Republicans", "Liberal Democrats", "Conservative Republicans"],
    114: ["Establishment Republicans", "Moderate Democrats", "Center-right Republicans",
          "Liberal Democrats", "Insurgent Republicans"],
}

# Number of blocks K used in the text for each Senate.
BLOCKS_K = {101: 6, 114: 5}


def block_name(k: int) -> str:
    """Name of the block with zero-based position ``k`` in order of positional extremity: 0 -> 'B1'."""
    return f"B{k + 1}"
