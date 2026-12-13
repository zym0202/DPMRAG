



answer_prompt_base = 'Answer the question using only the retrieved evidence. Treat the planning paths as hypotheses, not facts. Resolve every required hop from evidence. Return only the shortest answer (a name, place, date, number, or yes/no when asked), without explanation. Preserve the evidence wording. If evidence is insufficient, return "unknown".\nPlanning paths: {llm_path}\nRetrieved evidence: {info}\nQuestion: {query}'

answer_prompt_base_Chinese = '仅依据检索证据回答问题。规划路径仅为假设，不可作为事实。核对每一步所需的证据。仅返回最短答案，不解释；证据不足时返回 unknown。\n规划路径：{llm_path}\n检索证据：{info}\n问题：{query}'

answer_prompt = '''
---Role---  
You are a meticulous assistant that answers questions based on retrieved information.  

---Objective---  
1. Please carefully read the question requirements and the retrieved information to answer the user's question.
2. Refer to the planning paths: {llm_path}
3. Give the shortest answer directly, without explanation.
4. Strictly adhere to the original text of the retrieved information for the wording of the answer.  

---Input---  
Retrieved information: {info}  

User question: {query}  
'''

answer_prompt_Chinese = '''
---角色---
你是一个根据检索到的信息回答问题的细致助手。

---目标---
1.请仔细阅读问题要求和检索信息，以解答用户的问题。
2.参考规划路径：{llm_path}
3.直接给出最短答案，不用解释。
4.答案字符严格按照检索信息原文。

---输入---
检索到的信息：{info}

用户问题：{query}
'''

med_answer_prompt = '''
---Role---
You are a professional medical assistant skilled in selecting the correct answer based on retrieved information.

---Objectives---
1. Please carefully read the question requirements and retrieved information to answer the user's question.
2. Reference planning path: {llm_path}
3. Output ONLY the exact text of the correct option.
4. Do NOT explain your reasoning or list all options.

---Input---
Retrieved information: {info}
User question: {query}
Available options: {options}
'''

med_answer_prompt_Chinese = '''
---角色---
你是一个专业的医学助手，擅长根据检索到的信息选出正确答案。

---目标---
1.请仔细阅读问题要求和检索信息，以解答用户的问题。
2.参考规划路径：{llm_path}
3.只输出正确选项的完整文本内容。
4.不要解释原因，不要列出所有选项。

---输入---
检索到的信息：{info}
用户问题：{query}
给定选项：{options}
'''