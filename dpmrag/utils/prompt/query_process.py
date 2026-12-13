







query_build_path_prompt_base_Chinese = '从问题提取实体并从中选取关键实体。以实体、关系交替序列表示候选推理路径，未知中间实体用所需类型表示，不编造答案。仅返回一个 JSON 对象：{{"entities": ["实体"], "key": ["实体"], "paths": [["实体", "关系", "类型"]]}}。\n问题：{question}'

query_build_path_prompt_base = 'Extract named entities explicitly present in the question and select key entities from them. Plan candidate reasoning paths using entity/relation sequences; unknown intermediate entities may be represented by their requested type. Do not invent factual answers. Return one JSON object only: {{"entities": ["ENTITY"], "key": ["ENTITY"], "paths": [["ENTITY", "RELATION", "TYPE"]]}}. Use uppercase labels.\nQuestion: {question}'


query_build_path_prompt = """
Goal: Given a text, perform the following tasks:
1.Extract all entities directly from the text, and the entities must strictly come from the text.
2. Based on the extracted entities and the text, select fewer than four key entities. The key entities must be specific and clearly described.
3.Generate multiple path combinations based on these entities and the text content, using only the text content without adding any external information.
4.Generate paths from shortest to longest and add them sequentially.

Requirements:
The output should be represented as a dictionary containing two keys: entities (a list of entities extracted directly from the original text, formatted in UPPERCASE), key (selected based on the extracted entities, formatted in uppercase) and paths (a list of paths generated according to the extracted entities and the original text, formatted in UPPERCASE). All these dictionaries should be stored in a list to facilitate management and access.


Example:
Question: What country bordering France contains an airport that serves Nijmegen?
输出：
[
    {{
     "entities": ["FRANCE", "COUNTRY", "AIRPORT", "NIJMEGEN"],
     "key": ["FRANCE", "NIJMEGEN"],
     "paths": [["FRANCE", "BORDER", "COUNTRY"],
                ["COUNTRY", "CONTAIN", "AIRPORT"],
                ["AIRPORT", "SERVE", "NIJMEGEN"],
                ["FRANCE", "BORDER", "COUNTRY","CONTAIN", "AIRPORT"],
                ["COUNTRY","CONTAIN", "AIRPORT","SERVE", "NIJMEGEN"],
                ["FRANCE", "BORDER", "COUNTRY","CONTAIN", "AIRPORT","SERVE", "NIJMEGEN"]]
    }}
]


#########
Real_Data:
#########
Question:{question} 
"""

query_build_path_prompt_Chinese = """
目标：给定一个文本，执行以下任务：
1.直接从文本中提取所有实体，实体严格自于该文本。
2.根据提取的实体和文本选择少于4个关键实体。关键实体必须是具体描述。
3.根据这些实体和文本生成多条路径组合，仅限于文本内容，不得添加额外内容。
4.路径从短到长处理生成并添加。

要求：
输出应以一个字典的形式呈现，该字典包含两个键：entities（直接从原始文本中提取的实体列表，以大写形式格式化），key（根据提取的实体选择，以大写形式格式化）和 paths（根据提取的实体和原始文本生成的路径列表，也以大写形式格式化）。所有这些词典都应列在一个清单中，以便于管理和查阅。

示例:
问题：与法国接壤的哪个国家拥有一个服务于奈梅亨的机场？
输出：
[
    {{
     "entities": ["法国", "国家", "奈梅亨", "机场"],
     "key": ["法国", "奈梅亨"]
     "paths": [["法国", "接壤", "国家"],
                ["国家", "拥有", "机场"],
                ["机场", "服务", "奈梅亨"],
                ["法国", "接壤", "国家","拥有", "机场"],
                ["国家","拥有", "机场","服务", "奈梅亨"],
                ["法国", "接壤", "国家","拥有", "机场","服务", "奈梅亨"]]
    }}
]


##########
实际数据： 
########## 
问题:{query} 
"""