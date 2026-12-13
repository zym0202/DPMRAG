query_score_prompt = 'Verify whether the answer is fully supported by retrieved evidence across every required reasoning hop. Planning paths are hypotheses, not evidence. A short answer does not need to show its reasoning. Return only {{"questions": ["YES"]}} if supported, otherwise {{"questions": ["NO"]}}. Do not add explanations.\nQuestion: {question}\nPlanning paths: {path}\nEvidence: {info}\nAnswer: {answer}'

query_score_prompt_Chinese = '核对答案是否由检索证据支持，并覆盖问题所需的每一步推理。规划路径不是事实证据，短答案不要求展示推理。支持时仅返回 {{"questions": ["YES"]}}，否则仅返回 {{"questions": ["NO"]}}，不解释。\n问题：{question}\n规划路径：{path}\n证据：{info}\n答案：{answer}'




