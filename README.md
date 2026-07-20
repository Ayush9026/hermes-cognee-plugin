# Cognee Memory Provider for Hermes

An in-process, local knowledge-graph memory provider plugin for the Hermes Agent. It leverages **Cognee** (using embedded SQLite + LanceDB + Kuzu) to build and query semantic knowledge graphs directly from your agent's conversation history and actions.

---

## Installation & Setup

### 1. Clone the Plugin

For a standard Windows Hermes installation:

```cmd
cd %LOCALAPPDATA%\hermes\hermes-agent\plugins\memory
git clone https://github.com/Ayush9026/hermes-cognee-plugin.git cognee
```

### 2. Install Dependencies
Make sure `cognee` is installed in your python environment (the virtual environment that runs your Hermes Agent):
```bash
pip install cognee
```

### 3. Enable and Configure the Plugin
To activate this plugin in Hermes:
1. Run `hermes plugins` and ensure the plugin is discovered and enabled.
2. Run `hermes memory setup` to configure the required credentials:
   - Provide your **LLM API key** (e.g. OpenAI API key) when prompted. This key will be saved to your `.env` as `LLM_API_KEY` and is used by Cognee to build and query the knowledge graph.

### 4. Verification
Start a new Hermes session. The provider will initialize and inject the custom memory tools into the agent.

---

## Exposed Tools

When Cognee is active, Hermes gains access to two memory management tools:

1. **`cognee_store`**:
   - **Description**: Saves information to the long-term memory graph for future recall.
   - **Parameters**: `content` (string) — the information to remember.
   
2. **`cognee_search`**:
   - **Description**: Searches your long-term memory using Cognee's Graph Completion and Vector search.
   - **Parameters**: `query` (string) — the query or topic to look for.

---

## Configuration Details
- **Dataset**: All memories are stored in a dataset named `hermes`.
- **Search Limit**: Searches return up to `5` relevant context matches.
- **Storage Location**: All SQLite, LanceDB, and Kuzu database files are stored profile-isolated under `$HERMES_HOME/cognee/`.

