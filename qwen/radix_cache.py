"""RadixAttention-style automatic prefix-cache reuse (SGLang's core idea)
layered on top of the paged BlockPool.

A trie indexes every *complete* (exactly block_size tokens), immutable block
ever computed, keyed by its exact token contents. A new request's prompt is
matched against the tree block-by-block to find the longest prefix that any
previous sequence -- not just an identical previous prompt -- already
computed, and only the unmatched suffix needs a forward pass at all. This is
strictly more general than exact full-prompt caching: two requests that
share a system prompt but diverge afterward still share those blocks.

Blocks are only ever inserted once *complete*, so shared blocks are always
read-only from every sequence's point of view -- no copy-on-write splitting
is needed. A sequence's still-being-written tail block is always private.
"""

from __future__ import annotations

from .block_manager import BlockPool


class RadixNode:
    __slots__ = ("tokens", "block_id", "children", "ref_count", "last_access", "parent")

    def __init__(self, tokens: tuple[int, ...], block_id: int | None, parent: "RadixNode | None"):
        self.tokens = tokens
        self.block_id = block_id
        self.children: dict[tuple[int, ...], "RadixNode"] = {}
        self.ref_count = 0
        self.last_access = 0
        self.parent = parent


class RadixCache:
    def __init__(self, pool: BlockPool):
        self.pool = pool
        self.block_size = pool.block_size
        self.root = RadixNode(tokens=(), block_id=None, parent=None)
        self._clock = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], list[RadixNode]]:
        """Walk the tree following token_ids block by block.

        Returns the matched physical block ids (in order) and the nodes
        matched (each node's ref_count is incremented -- the caller must
        call `release` on this same list once the sequence is done with
        them). Only whole blocks ever match; a partially-matching final
        block is left for the caller to compute fresh.
        """
        node = self.root
        matched_block_ids: list[int] = []
        matched_nodes: list[RadixNode] = []
        pos = 0
        while pos + self.block_size <= len(token_ids):
            key = tuple(token_ids[pos : pos + self.block_size])
            child = node.children.get(key)
            if child is None:
                break
            child.ref_count += 1
            child.last_access = self._tick()
            matched_block_ids.append(child.block_id)
            matched_nodes.append(child)
            node = child
            pos += self.block_size
        return matched_block_ids, matched_nodes

    def release(self, nodes: list[RadixNode]) -> None:
        for node in nodes:
            node.ref_count -= 1

    def insert(self, token_ids: list[int], block_ids: list[int], attach_node: "RadixNode | None" = None) -> list[RadixNode]:
        """Insert this sequence's freshly-computed, complete blocks into the
        tree for future reuse. token_ids/block_ids cover only the new
        (post-match) suffix's whole blocks -- the caller excludes any
        already-matched prefix and any partial trailing block.

        attach_node is where this suffix's chain gets attached -- the
        deepest node match_prefix actually matched against (or None/root if
        nothing matched). Without this, a suffix would always be attached
        under the root as if it were a brand new top-level sequence, making
        it permanently unreachable via the correct path for future matching
        (a sequence's own later re-matches would silently stop at whatever
        was actually matched instead of continuing into its own cached
        continuation) and leaving it dangling, reachable only via the wrong
        path once ref_count drops to 0.

        Returns (nodes, actual_block_ids). `nodes` back these blocks (newly
        created, or an existing node if a concurrent/previous insert already
        cached the same content) with ref_count incremented, exactly like
        match_prefix's return value -- the calling sequence is still
        actively using these blocks for the rest of its own generation, so
        the caller must hold onto these and call `release` when done.
        `actual_block_ids` is the authoritative physical block id for each
        position -- when a position turned out to already be cached, this is
        the *existing* block, not the caller's own now-freed one, and the
        caller MUST overwrite its own table.block_ids with these: otherwise
        the table keeps pointing at a block that was just freed back to the
        pool and can be handed out to a completely unrelated future
        allocation -- silent KV-cache corruption via a dangling reference,
        not just a missed cache-reuse opportunity.
        """
        node = attach_node if attach_node is not None else self.root
        pos = 0
        bi = 0
        touched: list[RadixNode] = []
        actual_block_ids: list[int] = []
        while pos + self.block_size <= len(token_ids):
            key = tuple(token_ids[pos : pos + self.block_size])
            child = node.children.get(key)
            if child is None:
                child = RadixNode(tokens=key, block_id=block_ids[bi], parent=node)
                node.children[key] = child
            elif block_ids[bi] != child.block_id:
                # Another sequence already cached this exact block (e.g. a
                # concurrent request with the same prefix, or this same
                # sequence re-run after its own prior result was cached);
                # this sequence's own copy is redundant, free it rather than
                # duplicate it -- the caller must use child.block_id instead.
                self.pool.free([block_ids[bi]])
            child.ref_count += 1
            child.last_access = self._tick()
            touched.append(child)
            actual_block_ids.append(child.block_id)
            node = child
            pos += self.block_size
            bi += 1
        return touched, actual_block_ids

    def _pick_lru_evictable_leaf(self) -> RadixNode | None:
        best = None
        stack = [self.root]
        while stack:
            n = stack.pop()
            if not n.children and n.ref_count == 0 and n.block_id is not None:
                if best is None or n.last_access < best.last_access:
                    best = n
            stack.extend(n.children.values())
        return best

    def evict(self, num_blocks_needed: int) -> int:
        """Free least-recently-used, currently-unreferenced leaf blocks
        until num_blocks_needed more are free. Returns blocks actually freed."""
        freed = 0
        while freed < num_blocks_needed:
            leaf = self._pick_lru_evictable_leaf()
            if leaf is None:
                break
            del leaf.parent.children[leaf.tokens]
            self.pool.free([leaf.block_id])
            freed += 1
        return freed

    def reserve_with_eviction(self, n: int) -> None:
        if self.pool.num_free_blocks < n:
            self.evict(n - self.pool.num_free_blocks)
