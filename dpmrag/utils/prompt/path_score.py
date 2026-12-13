

single_path_score_prompt = """
Given a question, a list of original large language model planning paths, and a knowledge graph path to be scored.

Please perform the following tasks:
1. Analyze the question: {question}
2. Refer to the LLM planning paths: {llm_path}
3. Strictly follow the list order and length to score the relevance of paths in the list: 
{kg_path}

Scoring criteria (0-10 points):
- 10 points: The path completely matches the question requirements and can directly answer the question
- 8-9 points: The path is highly relevant and is a key path for solving the problem
- 6-7 points: The path is relevant and helpful for solving the problem
- 4-5 points: The path is partially relevant but has limited usefulness
- 1-3 points: The path is basically irrelevant
- 0 points: The path is completely irrelevant

Output requirements:
- Strict JSON format: {{"scores": [2,9,8,...]}}
- The length of the score list must exactly match the input path list.
- No content other than JSON output is allowed
"""

single_path_score_prompt_Chinese = """
给定一个问题，一个原始的大语言模型规划路径列表，和一个需要评分的知识图谱路径列表。

请执行以下任务：
1. 分析问题：{question}
2. 参考LLM规划路径：{llm_path}
3. 严格按照列表顺序和长度，对列表中的路径进行相关性评分：
{kg_path}

评分标准（0-10分）：
- 10分：路径完全匹配问题需求，能直接回答问题
- 8-9分：路径高度相关，是解决问题的关键路径
- 6-7分：路径相关，对解决问题有帮助
- 4-5分：路径部分相关，但作用有限
- 1-3分：路径基本不相关
- 0分：路径完全不相关

输出要求：
- 严格的JSON格式：{{"scores": [2,9,8,...]}}
- 评分列表长度必须与输入路径列表完全一致
- 禁止任何其他文本输出
"""