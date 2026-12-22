# Tools for AI assistants (MCP)

`gurulearn mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server. It lets an assistant do real machine learning on your files, on your computer.

```bash
pip install "gurulearn[mcp]"             # add extract to read documents: "gurulearn[mcp,extract]"
```

**Claude Code**

```bash
claude mcp add gurulearn -- gurulearn mcp --root /path/to/data
```

**Claude Desktop, Cursor and others that use a JSON file**

```json
{
  "mcpServers": {
    "gurulearn": {"command": "gurulearn", "args": ["mcp", "--root", "/path/to/data"]}
  }
}
```

If the assistant can't find the command, use the full path that `which gurulearn` (Windows: `where gurulearn`) prints.

## The tools

| Tool | What it does |
|---|---|
| `list_files` | lists the data folder |
| `check_data` | finds leaks, IDs, duplicates, drift and other problems |
| `train_model` | trains and keeps a model, and returns its scores, drivers and leak warnings |
| `predict` | predicts for a file or for rows typed in the chat, or forecasts ahead |
| `find_unusual_rows` | finds likely fraud, faults or typing errors |
| `extract_document` | reads fields from invoices, receipts, statements and forms |

## What the assistant can see

- Tools read files inside `--root` only. Links that lead outside, web addresses and databases are refused.
- gurulearn doesn't upload files. The assistant does receive what a tool returns: column names, example values, scores and up to 50 rows. If the assistant is a cloud service, that part leaves your computer.
- Saved models can run code when opened, so `predict` opens only models this server trained. They are kept in `~/.gurulearn/models`.
