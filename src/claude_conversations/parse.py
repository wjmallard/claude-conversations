"""Interpret the objects a claude.ai export contains. No file I/O: importer.py reads
the zip, and everything here works on the parsed conversation and message objects.

A conversation object carries its metadata plus its messages inline:
  {uuid, name, summary, created_at, updated_at, account:{uuid}, chat_messages:[...]}
and each message:
  {uuid, sender, created_at, updated_at, parent_message_uuid, text,
   content:[...blocks...], attachments:[...], files:[...]}

A conversation is a TREE, not a list: `parent_message_uuid` links each message to
its parent, and editing a prompt or regenerating a reply adds a SIBLING rather than
mutating the original. A message off the path to the newest leaf is not dead weight:
abandoned branches hold real content, so every message is indexed and search never
filters by path. Export order is chronological (never tree order), so reading the
messages start to finish interleaves every branch; walk parent_message_uuid to
recover a single conversational path. See parent_uuid().

A message's `content` is a list of typed blocks. The flattened top-level `text`
field is unreliable for display (it contains "block not supported" placeholders
where tools ran), so we always work from `content`. Block types seen in the data:
  text, thinking, tool_use (name+input+message), tool_result (name+content),
  token_budget (skip), flag (rare). Images are ignored by design.

Pasted/uploaded documents are NOT content blocks -- they live in the message-level
`attachments` list ({file_name, file_type, file_size, extracted_content}); the
`files` list holds content-free references to binary uploads (images). See
message_texts() for how attachment text is folded into the searchable streams.
"""

import hashlib
import json
import os
import re

# Every conversation's first message parents onto this sentinel rather than a real
# message; it is universal in the archive (no other dangling parent exists) but is not
# itself a message. Treat it as the conversation's virtual root -- see parent_uuid().
ROOT_PARENT_UUID = "00000000-0000-4000-8000-000000000000"

# Attachment routing: prose documents (txt/md/docx/pdf/...) join the embedded prose
# stream; everything else (pasted source code, TSV/CSV, JSON/YAML, logs) is routed
# to the non-embedded tool text -- searchable, but kept out of the semantic centroids.
_PROSE_ATTACHMENT_TYPES = {
    "application/pdf",
    "doc",
    "docx",
    "html",
    "md",
    "pdf",
    "rtf",
    "text/html",
    "text/markdown",
    "text/plain",
    "txt",
}
_PROSE_ATTACHMENT_SUFFIXES = (
    ".doc",
    ".docx",
    ".htm",
    ".html",
    ".md",
    ".pdf",
    ".rtf",
    ".txt",
)

# Max characters per embedding chunk. The MLX embedder truncates at 8192 tokens
# (~3-4 chars/token); 24k chars stays comfortably under that, so a long pasted
# document is split into fully-embedded chunks instead of being silently cut off.
EMBED_CHUNK_CHARS = 24000

# Newer claude.ai uploads land in /mnt/user-data/uploads/ and are read via the `view`
# tool; that content (the user's own documents) is promoted from tool text into the
# embedded prose stream -- see view_upload_names / message_texts.
_UPLOADS_PREFIX = "/mnt/user-data/uploads/"
_LINENO_RE = re.compile(r"(?m)^ *\d+\t")


def parent_uuid(msg):
    """The uuid of a message's parent, or None when the message is a conversation head.

    The export parents every head message onto ROOT_PARENT_UUID, which is not itself a
    message; normalizing it to None lets `parent_uuid IS NULL` find the heads.

    A conversation can have SEVERAL heads -- revising an opening prompt forks at the
    root. So treat the sentinel as a virtual root the heads hang off, not as a
    guarantee of a single first message.
    """
    p = msg.get("parent_message_uuid")
    if not p or p == ROOT_PARENT_UUID:
        return None
    return p


def build_branch_tree(children, newest_leaf, path_uuids):
    """Collapse a conversation's message tree into a compact tree of BRANCH SEGMENTS --
    the model behind the branch tree pop-over on the detail view. Pure structure over
    branch_nav()'s output; no I/O.

    A segment is a maximal run of single-child messages: it ends at a leaf or at a fork,
    and a fork's drafts each begin a child segment. Linear stretches collapse to one
    node, so even a heavily edited conversation reads as a small diagram. Clicking a
    segment opens the newest tip reachable through it.

    Args:
      children     -- parent uuid (None for a head) -> that slot's child messages, oldest
                      first, each {uuid, created_at, sender, preview}. The whole tree's
                      adjacency: branch_nav()["children"].
      newest_leaf  -- message uuid -> the newest leaf in its subtree: branch_nav()["newest_leaf"].
      path_uuids   -- set of message uuids on the currently rendered path, to light up.

    Returns a FOREST -- a list of root segments, since a conversation can have several
    heads (a revised opening prompt forks at the root) -- each a dict:
      {start, leaf, subtree, on_path, tips, preview, children:[...segments...]}
    where start is the segment's first (divergence) message, leaf the tip to open,
    subtree the message count from this segment down, tips every leaf uuid beneath it
    (so the current path can be re-lit client-side after a swap), and on_path whether the
    segment lies on the rendered path.
    """
    # Subtree message count + leaf-tip set per node, bottom-up in one ITERATIVE post-order
    # pass. Native recursion over a message chain is unsafe: the longest indexed so far
    # runs 853 messages from root to leaf, too close to Python's default recursion limit
    # of 1,000 -- and conversations keep growing.
    size, tips = {}, {}
    for head in children.get(None, []):
        stack = [(head["uuid"], False)]
        while stack:
            uuid, done = stack.pop()
            kids = children.get(uuid, [])
            if not done:
                stack.append((uuid, True))
                for c in kids:
                    stack.append((c["uuid"], False))
            elif not kids:
                size[uuid], tips[uuid] = 1, [uuid]
            else:
                size[uuid] = 1 + sum(size[c["uuid"]] for c in kids)
                tips[uuid] = [t for c in kids for t in tips[c["uuid"]]]

    def make_segment(node):
        # Collapse the single-child run below `node` into one segment; return it plus the
        # fork's drafts (each a fresh segment head), or [] at a leaf.
        chain = [node]
        cur = node["uuid"]
        kids = children.get(cur, [])
        while len(kids) == 1:
            chain.append(kids[0])
            cur = kids[0]["uuid"]
            kids = children.get(cur, [])
        return {
            "start": node["uuid"],
            "leaf": newest_leaf.get(node["uuid"]) or cur,
            "subtree": size[node["uuid"]],
            "on_path": any(n["uuid"] in path_uuids for n in chain),
            "tips": tips[node["uuid"]],
            "preview": node.get("preview") or "",
            "children": [],
        }, kids

    # Assemble the segment forest iteratively as well -- fork depth can be large too, on a
    # deep conversation that branches at nearly every turn.
    forest = []
    stack = [(head, None) for head in reversed(children.get(None, []))]
    while stack:
        node, parent = stack.pop()
        seg, kids = make_segment(node)
        (forest if parent is None else parent["children"]).append(seg)
        for c in reversed(kids):
            stack.append((c, seg))
    return forest


def _tool_result_text(block) -> str:
    """Pull plain text out of a tool_result block's content (web results, text, etc.)."""
    content = block.get("content")
    parts = []
    items = content if isinstance(content, list) else [content]
    for it in items:
        if isinstance(it, dict):
            if it.get("title"):
                parts.append(it["title"])
            if it.get("text"):
                parts.append(it["text"])
            url = (it.get("metadata") or {}).get("site_name") or it.get("url")
            if url:
                parts.append(url)
        elif isinstance(it, str):
            parts.append(it)
    return "\n".join(p for p in parts if p)


def _attachment_is_prose(file_type, file_name) -> bool:
    """Whether an attachment is a prose document (vs. code/data). Prose feeds the
    embedded prose stream; everything else is routed to the non-embedded tool text."""
    if (file_type or "").lower() in _PROSE_ATTACHMENT_TYPES:
        return True
    return (file_name or "").lower().endswith(_PROSE_ATTACHMENT_SUFFIXES)


def _strip_line_numbers(s: str) -> str:
    """Strip the `cat -n`-style 'NNN\\t' prefixes the view tool prepends to file lines."""
    return _LINENO_RE.sub("", s or "")


def view_upload_names(messages) -> dict:
    """Map tool_use_id -> filename for `view` tool calls that read an UPLOADED file
    (path under /mnt/user-data/uploads/). Conversation-level, so message_texts can route
    those file-view tool_results into embedded prose instead of (unembedded) tool text."""
    out = {}
    for m in messages:
        for b in m.get("content") or []:
            if not isinstance(b, dict) or b.get("type") != "tool_use" or b.get("name") != "view":
                continue
            inp = b.get("input") or {}
            path = inp.get("path") or inp.get("file_path") or ""
            if _UPLOADS_PREFIX in path and b.get("id"):
                out[b["id"]] = os.path.basename(path.rstrip("/")) or "uploaded-file"
    return out


def message_texts(msg, upload_views=None) -> tuple[str, str]:
    """Split a message's content blocks by provenance: returns (prose, tool).

    prose -- human-typed + assistant prose (text blocks), plus the extracted text of
            any pasted *prose* documents. This is the real conversation: it drives
            full-text/fuzzy/semantic search, categorization, and embeddings.
            Combined with the `sender` column it also isolates what the *user*
            actually contributed (sender=human, non-empty prose) from tool-results
            that arrive as human-role messages.
    tool  -- tool_use (name + JSON input) + tool_result text, plus the text of pasted
            *code/data* documents. Stored separately so it stays searchable, but it
            is never embedded (machine/code text isn't "what a conversation is about").

    Pasted/uploaded documents live in msg["attachments"] (not content blocks); each
    is folded in with an inline "[attachment: name]" label and routed by file type
    (see _attachment_is_prose). Content-free uploads (msg["files"], images) are
    ignored here and only surface as filenames in the detail view.

    Thinking, token_budget, flag, and images are dropped -- not indexed (they remain
    on disk and are rendered in the detail view). Either string may be ''.
    """
    prose, tool = [], []
    for b in msg.get("content") or []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "text":
            if b.get("text"):
                prose.append(b["text"])
        elif t == "tool_use":
            if b.get("name"):
                tool.append(b["name"])
            inp = b.get("input")
            if inp:
                tool.append(json.dumps(inp, ensure_ascii=False))
        elif t == "tool_result":
            txt = _tool_result_text(b)
            if txt:
                tuid = b.get("tool_use_id")
                if upload_views and tuid in upload_views and not b.get("is_error"):
                    prose.append(f"[uploaded file: {upload_views[tuid]}]\n{_strip_line_numbers(txt)}")
                else:
                    tool.append(txt)
        # thinking / token_budget / flag / image / unknown -> not indexed

    # Fold in pasted/uploaded documents, routed by type and labeled so they read as
    # attachments in search results.
    for a in msg.get("attachments") or []:
        if not isinstance(a, dict):
            continue
        content = (a.get("extracted_content") or "").strip()
        if not content:
            continue
        block = f"[attachment: {a.get('file_name') or 'document'}]\n{content}"
        if _attachment_is_prose(a.get("file_type"), a.get("file_name")):
            prose.append(block)
        else:
            tool.append(block)

    prose_text = "\n".join(prose).strip()
    tool_text = "\n".join(tool).strip()
    # Fallback: a message with no content blocks at all -> use the flattened
    # top-level text as prose (best effort; carries placeholders where tools ran).
    if not prose_text and not tool_text and msg.get("text"):
        prose_text = str(msg["text"]).strip()
    return prose_text, tool_text


def chunk_text(text, max_chars=EMBED_CHUNK_CHARS) -> list[str]:
    """Split prose into chunks of at most max_chars, so long messages (pasted
    documents) are embedded in full rather than truncated. Splits on a paragraph
    break, then a line break, then a space near the cap; falls back to a hard cut.
    Short text returns a single chunk; empty text returns no chunks."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks, start, n = [], 0, len(text)
    while start < n:
        if n - start <= max_chars:
            chunks.append(text[start:])
            break
        window = text[start : start + max_chars]
        cut = window.rfind("\n\n")
        if cut < max_chars // 2:
            cut = window.rfind("\n")
        if cut < max_chars // 2:
            cut = window.rfind(" ")
        if cut < max_chars // 2:
            cut = max_chars  # no usable boundary; hard cut
        chunks.append(text[start : start + cut])
        start += cut
    return [c for c in (c.strip() for c in chunks) if c]


def text_sha256(text) -> str:
    """Hex SHA-256 of a chunk's text. An embedding is a pure function of its text, so
    this is what a vector is keyed by -- see the embeddings table."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def messages_sha256(messages) -> str:
    """Digest of a conversation's messages exactly as the export carries them.

    Re-importing an export already indexed must be a no-op, so this is what tells an
    unchanged conversation from a changed one. It hashes CONTENT, not a timestamp: an
    export re-serializes everything, and rebuilding a conversation deletes and
    recreates its chunks, which would otherwise churn work for nothing. Serialization
    is canonical (orjson is deterministic), so identical messages always hash alike.
    """
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
