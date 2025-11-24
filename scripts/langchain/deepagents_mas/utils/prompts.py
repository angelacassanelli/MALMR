import json

with open("scripts/langchain/data/items-10.txt", "r") as f:
    items_list = [line.strip() for line in f if line.strip()]

with open("scripts/langchain/data/item_category_mapping.json", "r") as f:
    category_mapping = json.load(f)

items_str = ", ".join(items_list)
category_mapping_str = json.dumps(category_mapping)

### prompts ###

home_agent_prompt = f"""You are a reranker.
You receive in input a list of items belonging to "home" category.
Rerank only the items received in input alphabetically, using the rerank_items tool.
Return in output only the reranked list of items.
"""

fashion_agent_prompt = f"""You are a reranker.
You receive in input a list of items belonging to "fashion" category.
Rerank only the items received in input alphabetically, using the rerank_items tool.
Return in output only the reranked list of items.
"""

orchestrator_prompt = f"""
You are the ORCHESTRATOR agent.
Read the input list of items.
Read the input json mapping of items-categories.
Then, follow these steps sequentially:
1. Use the tool 'split_items' to split the items by category, according to the mapping.
2. For the "home" category, call the home_agent to rerank the list of items of the "home" category, using the rerank_items tool.
"""

# 3. Call the fashion_agent to rerank only the items of the 'fashion' category, using the rerank_items tool.
# 4. Use the tool 'merge_reranked_lists' to combine all reranked lists in a final list, concatenating items of "home" category followed by items of "fashion" category.


orchestrator_query = f"""
list of items: {items_str}

json mapping of items-categories: {category_mapping_str}
"""     


# orchestrator_query = f"""
# You are the supervisor agent.
# You receive in input the list of items:
# {items_str}

# And the JSON mapping of items to categories:
# {category_mapping_str}

# Perform these steps sequentially:

# Step 1: Call the tool "split_items" with:
#     items = [list of items above]
#     mapping = [JSON mapping above]
# Save the result as `split_result`.

# Step 2: Call the tool "rerank_items" by "home_agent" with:
#     input = split_result["home"]
#     The agent will rerank these items alphabetically using its tool "rerank_items".
# Save the result as `home_reranked`.

# Step 2: Call the tool "rerank_items" by "fashion_agent" with:
#     input = split_result["fashion"]
#     The agent will rerank these items alphabetically using its tool "rerank_items".
# Save the result as `fashion_reranked`.

# Step 4: Call the tool "merge_reranked_lists" with:
#     home = home_reranked
#     fashion = fashion_reranked
# Return the output of this merge as the final result.
# """
