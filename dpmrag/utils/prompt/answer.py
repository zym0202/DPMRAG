



answer_prompt = 'Answer the question using only the retrieved evidence. Treat the planning paths as hypotheses, not facts. Resolve every required hop from evidence. Return only the shortest answer (a name, place, date, number, or yes/no when asked), without explanation. Preserve the evidence wording. If evidence is insufficient, return "unknown".\nPlanning paths: {llm_path}\nRetrieved evidence: {info}\nQuestion: {query}'

answer_prompt_Chinese = '仅依据检索证据回答问题。规划路径仅为假设，不可作为事实。核对每一步所需的证据。仅返回最短答案，不解释；证据不足时返回 unknown。\n规划路径：{llm_path}\n检索证据：{info}\n问题：{query}'

