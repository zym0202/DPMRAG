sence_explore_prompt="""
Given a question and some retrieved relevant text chunks.
Question: {question}
Text chunk list: {text}

Task requirements:
1. Core entity: Identify the most central entity from the question.
2. Bridging entity: Find the key entity from the text chunks that is related to the core entity and can help answer the question.
3. Entity requirements: Must be precise descriptions.
4. Source rules: The core entity must come from the question, and the bridging entity must come from the text chunks.

Please output in JSON format: {{"key": ["core entity", "bridging entity"]}}

Do not return any content other than JSON.
"""

sence_explore_prompt_Chinese ="""
给定一个问题和一些检索到的相关文本块。
问题：{question}
文本块列表：{text}

任务要求：
1. 核心实体：从问题中识别最核心的实体。
2. 桥接实体：从文本块中找出与核心实体相关，且能帮助回答问题的关键实体。
3. 实体要求：必须是精确描述。
4. 来源规则：核心实体必须来自问题，桥接实体必须来自文本块。

请输出JSON格式：{{"key": ["核心实体", "桥接实体"]}}

禁止返回除了JSON之外的内容。
"""