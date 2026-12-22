# Security

Please report vulnerabilities privately through [GitHub security advisories](https://github.com/guru-dharsan-git/gurulearn/security/advisories/new), not in a public issue. Fixes are made for the latest release.

## Things to know

- **Only load models you trust.** `gl.load` opens `.joblib` files, which are Python pickles and can run code when opened. This is true of scikit-learn models in general.
- **The MCP server** (`gurulearn mcp`) reads files only inside the folder given with `--root` and opens only models it trained itself. An assistant can still see whatever its tools return, so don't point it at a folder whose contents the assistant must not know.
- **No telemetry.** gurulearn sends nothing anywhere by itself. Data leaves your computer only if you choose a hosted LLM or read from a URL or database.
