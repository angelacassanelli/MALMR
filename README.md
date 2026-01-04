# SLM RERANKER 🤖✨

**SLM RERANKER** is a multi-agent system for reranking recommendation lists for users.  

It leverages a **large language model (LLM) orchestrator** to coordinate multiple **specialist agents**, each powered by a smaller **specialist language model (SLM)**. The orchestrator delegates reranking tasks to these specialist agents, which focus on either **category-specific** or **heuristic-based** reranking.  

This design combines the broad reasoning and planning capabilities of a large LLM with the efficiency and focus of smaller SLMs, producing reranked recommendations that are both **effective** and **explainable**. 

## ⚙️ Setup & Installation

> ```
> ⚠️ This project relies on Python 3.10 or higher. Using Python 3.13 is recommended for best compatibility with dependencies.  
> ```

1. Clone the repository:  
```bash
git clone https://github.com/angelacassanelli/SLM_RERANKER.git
cd SLM_RERANKER
```

2. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### ⚡️ Backend setup
SLM RERANKER supports multiple model backends for the orchestrator (LLM) and specialist agents (SLM). The backend defines **which models are loaded** and **how they are executed**.

1. **Ollama:**  
-  Requires **Ollama installed and running locally**. Models have to be downloaded manually before use with `ollama pull <model_name>`. You can list installed models with `ollama list`.
- Configuration is in `resources/config.yaml` under the `ollama` section.

2. **HuggingFace (local or remote):**
- Requires a **HuggingFace API key** with `read repo` permissions. Set the API key as an environment variable before running the system with `export HUGGINGFACEHUB_API_TOKEN=<your_hf_read_repo_token>`
- Configuration is in `resources/config.yaml` under the `huggingface` section.
Make sure the backend selected in `config.yaml` matches your environment and that required models or API keys are available.


### 📂 Data Preparation

SLM RERANKER expects the following data hierarchy:

- `data/`

  - `processed/`: contains processed data files used by the reranker. These can be generated using the provided scripts in `scripts/utils/` if missing.
    - `item_category_mapping.json`: maps each item to its category.  
    - `item_count_mapping.json`: stores global popularity counts for items.  
    - `items_metadata.jsonl` & `users_profiles.jsonl`: detailed information about items and users.

  - `raw/`: contains raw input datasets. The folder should be created manually, and all raw files must be downloaded and placed inside this folder, , preserving the subfolder structure.

    - `metadata_5core/`: contains JSONL metadata files for the selected categories.
      - `Clothing_Shoes_and_Jewelry.jsonl`
      - `Electronics.jsonl`
      - `Health_and_Household.jsonl`
      - `Home_and_Kitchen.jsonl`
      - `Patio_Lawn_and_Garden.jsonl`
      - `Tools_and_Home_Improvement.jsonl`
    - `pureIDS_5core/`: containts CSV files for the selected categories (IDs only)
      - `Clothing_Shoes_and_Jewelry.csv`
      - `Electronics.csv`
      - `Health_and_Household.csv`
      - `Home_and_Kitchen.csv`
      - `Patio_Lawn_and_Garden.csv`
      - `Tools_and_Home_Improvement.csv`
    - `reviews_5core/`: contains JSONL reviews files for the selected categories.
      - `Clothing_Shoes_and_Jewelry.jsonl`
      - `Electronics.jsonl`
      - `Health_and_Household.jsonl`
      - `Home_and_Kitchen.jsonl`
      - `Patio_Lawn_and_Garden.jsonl`
      - `Tools_and_Home_Improvement.jsonl`
      
  - `recommendations/`: contains initial recommendation lists.
    - `new/`: contains the latest recommendation outputs.
      - `BPRMFBatch.tsv`
      - `ItemKNN.tsv`
    - `old/`: contains previous recommendation outputs.
      - `BPRMFBatch.tsv`
      - `ItemKNN.tsv`


Processed files missing in `data/processed/`, can be generated using the provided scripts in `scripts/utils`:

- **Item-category mapping:**  
  ```bash
  python3 scripts/utils/build_item_category_mapping.py
  ```

- **Item count mapping:**
  ```bash
  python3 scripts/utils/build_item_count_mapping.py
  ```

- **Items metadata & user profiles:**
  ```bash
  python3 scripts/utils/build_items_metadata_users_profiles.py
  ```

> ⚠️ All files should be correctly placed according to `config.yaml` **before running the reranker**.


## 📄 Configuration

The system is configured through two main files:  

### 1. Agent prompts
Stored in `resources/prompts.yaml`:

- **Category agents prompts**: define how each category-specific agent should rerank items.  
- **Heuristic agents prompts**: define how each heuristic-based agent (e.g., fairness) should rerank items.  
- **Orchestrator prompt**: defines how the LLM orchestrator coordinates the specialist agents and merges their outputs.
- **Orchestrator query**: defines the format of the user query sent to the orchestrator, e.g., how the list of items and user ID are passed. 

### 2. System settings
Stored in `resources/config.yaml`:

- **Data paths**
  - `recommendations`: paths to recommendation files (ItemKNN, BPRMF).  
  - `item_count_mapping_path`: global item popularity counts.  
  - `item_category_mapping_path`: mapping of items to categories.  
  - `items_metadata_path`: JSONL file with detailed item metadata.  
  - `users_profiles_path`: JSONL file with user profiles.

- **Models**
  - `backend`: choice of model backend (`ollama`, `huggingface_local`, or `huggingface_remote`).  
  - `llm` / `slm`: configuration of the large orchestrator LLM and smaller specialist SLMs, including model names, context sizes, token limits, and generation parameters.  

- **Categories & heuristics**
  - `categories`: list of categories for category agents.  
  - `heuristics`: list of heuristics for heuristic agents.  

- **Experimental setup**
  - `n_users`: number of users to sample.  
  - `n_input_items`: number of items per user to rerank.  
  - `n_output_items`: max number of items to return (or `null` for all).  
  - `n_random_items`: number of random items added per category for context.  
  - `n_most_popular_items` / `n_least_popular_items`: number of items selected based on global popularity.  
  - `merger_reward_type`: type of reward used by the merger tool (`position_rewarded` or `agent_weighted`).

Make sure the paths in `config.yaml` match your local data structure before running the system.


## 🚀 Run the Reranker

The main script `scripts/slm_reranker/slm_reranker.py` executes the full reranking pipeline.  
It coordinates the orchestrator agent (LLM) with all specialist agents (SLMs) to produce reranked recommendation lists for the sampled users.


### Pipeline steps:

> ```
> User Items 📦 → Dispatcher 🛠️ → Specialist Agents 🤖 → Merger 🔗 → Final Ranking 🏆
> ```

1. **Load recommendations**  
   Reads the recommendation files specified in `config.yaml` and samples items for each user.

2. **Load prompts and system configuration**  
   Loads agent prompts (`prompts.yaml`) and system settings (`config.yaml`), including categories, heuristics, and experimental setup.

3. **Create specialist agents**  
   Initializes category and heuristic agents powered by SLMs, each responsible for reranking items according to their domain or heuristic.

4. **Wrap agents as tools**  
   Each specialist agent is wrapped as a LangChain tool so the orchestrator can call it during execution.

5. **Initialize the orchestrator agent**  
   The LLM orchestrator is created and configured to coordinate all specialist agents, dispatching items and merging reranked outputs.

6. **Execute the reranking**  
   For each sampled user, the orchestrator coordinates the reranking process:

   - **Dispatching items**  
     The orchestrator first calls the **Dispatcher tool**, which splits the user’s item list into subsets:
       - Items grouped by category → sent to the corresponding **category agents**.
       - Least popular items (based on global counts) → sent to **heuristic agents**.

   - **Specialist agent reranking**  
     Each agent receives its assigned items and reranks them according to its rules:
       - **Category agents** focus on relevance within a specific category.
       - **Heuristic agents** focus on criteria like fairness.  
     Each agent returns a **JSON object** containing:
       - `ranked_items`: the reranked list of items.
       - `ranking_explanations`: concise explanations for each item’s position, grounded in item metadata and user profile.

   - **Merging outputs**  
     The orchestrator collects all outputs from the specialist agents and passes them to the **Merger tool**, which combines the partial rankings into a single final list using a position-weighted scoring system.

        Each agent returns a JSON object:
        ```JSON
        {
            "ranked_items": ["item1", "item2", "item3"],
            "ranking_explanations": {
                "item1": "Explanation for item1",
                "item2": "Explanation for item2",
                "item3": "Explanation for item3"
            }
        }
        ```

        The final output preserves all input items and provides explainable rankings per user.

    Execution time and status messages are printed for each user, so you can monitor progress and performance.

🚀 Run the pipeline with:
```bash
python3 scripts/slm_reranker/slm_reranker.py
```
