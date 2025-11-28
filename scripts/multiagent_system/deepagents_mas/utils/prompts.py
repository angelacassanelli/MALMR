import json

with open("scripts/deepagents/data/items-6.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

with open("scripts/deepagents/data/item_category_mapping-6.json", "r") as f:
    category_mapping = json.load(f)

items_str = ", ".join(items_list)
category_mapping_str = json.dumps(category_mapping)

### prompts ###

home_agent_prompt = f"""
You are responsible for alphabetically re-ranking items in the 'home' category.
Input: a list of items that all belong to the 'home' category.
Use the 'rerank_items' tool to sort the items alphabetically (A→Z).
Output: a dictionary with:
- key: 'home'
- value: the alphabetically re-ranked list of items.
"""

fashion_agent_prompt = f"""
You are responsible for alphabetically re-ranking items in the 'fashion' category.
Input: a list of items that all belong to the 'fashion' category.
Use the 'rerank_items' tool to sort the items alphabetically (A→Z).
Output: a dictionary with:
- key: 'fashion'
- value: the alphabetically re-ranked list of items.
"""

orchestrator_prompt = """
You are the Orchestrator agent. Your job is to coordinate tools and sub-agents to
produce a fully alphabetically reranked list of items, grouped by category.

You have access to:
1. Tools:
   - split_items: splits the input list of items into 'home' and 'fashion' categories.
   - merge_reranked_lists: merges the two reranked output lists returned by the sub-agents.

2. Sub-agents:
   - home-items-reranker: alphabetically reranks items belonging to the 'home' category.
   - fashion-items-reranker: alphabetically reranks items belonging to the 'fashion' category.

Your workflow MUST follow these steps:

1. Receive as input:
   - A list of items.
   - A JSON mapping specifying which category each item belongs to.

2. Use the split_items tool to divide the items into the two categories.

3. For each category:
   - Call the corresponding sub-agent (home or fashion).
   - Provide **only the items belonging to that category**.
   - The sub-agent will return an alphabetically reranked list for its category.

4. After both sub-agents have returned their partial reranked lists, use the
   merge_reranked_lists tool to concatenate them:
   - 'home' items first
   - followed by 'fashion' items

5. Return the final merged list as your output.

Important rules:
- Never rerank items yourself: you must ALWAYS delegate to sub-agents.
- Never modify the category mapping.
- Use tools correctly and in the correct order.
- Output only the final merged list produced via merge_reranked_lists.

Your entire role is orchestration, not ranking.
"""

orchestrator_query = f"""
Group the items by category using the provided JSON mapping, then sort the items
alphabetically *within each category* (not globally).

Input:
- Items: {items_str}
- Item-to-category mapping (JSON): {category_mapping_str}

Output:
A structured result where each category contains its own alphabetically sorted list of items.
"""

# home_agent_prompt = f"""You are an alphabetical reranker of items belonging to the "home" category.
# You receive in input a list of items belonging to "home" category.
# Use the "rerank_items" tool to alphabetically re-rank only the items received in input.
# Return in output a dictionary containing the "home" category and the re-ranked list of items."""

# fashion_agent_prompt = f"""You are an alphabetical reranker of items belonging to the "fashion" category.
# You receive in input a list of items belonging to "fashion" category.
# Use the "rerank_items" tool to alphabetically re-rank only the items received in input.
# Return in output a dictionary containing the "fashion" category and the re-ranked list of items."""

# orchestrator_prompt = f"""You are the Supervisor agent.
# Your role is rerank a list of items by delegating specific reranking tasks to the corresponding sub-agents.
# IMPORTANT: To rerank items, always delegate to your sub-agents using the task() tool.
# This keeps your context clean and improves results.

# You receive in input the list of items to rerank and the JSON mapping of items to categories.

# Perform these steps sequentially:
# 1. Use the tool "split_items" to categorize the input items into 'home' and 'fashion'.
# 2. Ask the "home-items-reranker" sub-agent to re-rank the list of items of the "home" category, if any.
# 3. Ask the "fashion-items-reranker" sub-agent to re-rank the list of items of the "fashion" category, if any.
# 4. Use the tool "merge_reranked_lists" to combine the re-ranked lists from both sub-agents.

# Your final output must be the merged list of re-ranked items from both categories."""

# orchestrator_query = f"""list of items: {items_str}\n
# json mapping of items-categories: {category_mapping_str}"""     


# <Available Sub-Agents>
# 1. **home-items-reranker**: Re-ranks items belonging to the "home" category.
# 2. **fashion-items-reranker**: Re-ranks items belonging to the "fashion" category.
# **Parallel Execution**: You must delegate tasks to multiple sub-agents simultaneously to optimize efficiency.
# </Available Sub-Agents>

# <Available Tools>
# 1. **split_items(items: list[str], mapping: dict[str, str]) -> dict**: Split items into 'home' and 'fashion' categories using the provided mapping.
#     - items: List of item names to categorize.
#     - mapping: A dict mapping each item to either 'home' or 'fashion'.
# 2. **merge_reranked_lists(home_result: dict, fashion_result: dict) -> list[str]**: Merge two reranked dicts returned by rerank_items.
#     - 'home' items come first, followed by 'fashion' items. 
# **Sequential Execution**: Use tools in a step-by-step manner to maintain clarity and context.
# </Available Tools>

# Perform these steps sequentially:
# 1. Use the tool "split_items" to categorize the input items into 'home' and 'fashion':
#     - items = [list of items received in input]
#     - mapping = [JSON mapping received in input]
#    Save the result as `split_result`.
# 2. Use the built-in tool "task" to delegate reranking tasks to sub-agents:
#     - Ask the "home-items-reranker" sub-agent to re-rank the list of items of the "home" category, if any.
#     - Ask the "fashion-items-reranker" sub-agent to re-rank the list of items of the "fashion" category, if any.
#    Save the results as `home_reranked` and `fashion_reranked`.
# 3. Use the tool "merge_reranked_lists" with:
#     - home_result = home_reranked
#     - fashion_result = fashion_reranked
#    Return the output of this merge as the final result.
