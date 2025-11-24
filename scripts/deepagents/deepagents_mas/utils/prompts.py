import json

with open("scripts/langchain/data/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

with open("scripts/langchain/data/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

items_str = ", ".join(items_list)
category_mapping_str = json.dumps(category_mapping)

### prompts ###

home_agent_prompt = f"""You are an alphabetical reranker of items belonging to the "home" category.
You receive in input a list of items belonging to "home" category.
Use the "rerank_items" tool to alphabetically re-rank only the items received in input.
Return in output a dictionary containing the "home" category and the re-ranked list of items."""

fashion_agent_prompt = f"""You are an alphabetical reranker of items belonging to the "fashion" category.
You receive in input a list of items belonging to "fashion" category.
Use the "rerank_items" tool to alphabetically re-rank only the items received in input.
Return in output a dictionary containing the "fashion" category and the re-ranked list of items."""

orchestrator_prompt = f"""You are the Supervisor agent.
Your role is rerank a list of items by delegating specific reranking tasks to the corresponding sub-agents.
IMPORTANT: To rerank items, always delegate to your sub-agents using the task() tool.
This keeps your context clean and improves results.

You receive in input the list of items to rerank and the JSON mapping of items to categories.

Perform these steps sequentially:
1. Use the tool "split_items" to categorize the input items into 'home' and 'fashion'.
2. Ask the "home-items-reranker" sub-agent to re-rank the list of items of the "home" category, if any.
3. Ask the "fashion-items-reranker" sub-agent to re-rank the list of items of the "fashion" category, if any.
4. Use the tool "merge_reranked_lists" to combine the re-ranked lists from both sub-agents.

Your final output must be the merged list of re-ranked items from both categories."""

orchestrator_query = f"""list of items: {items_str}\n
json mapping of items-categories: {category_mapping_str}"""     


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
