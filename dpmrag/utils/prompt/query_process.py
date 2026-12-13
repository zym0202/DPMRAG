







query_build_path_prompt_Chinese = '从问题提取实体并从中选取关键实体。以实体、关系交替序列表示候选推理路径，未知中间实体用所需类型表示，不编造答案。仅返回一个 JSON 对象：{{"entities": ["实体"], "key": ["实体"], "paths": [["实体", "关系", "类型"]]}}。\n问题：{question}'

query_build_path_prompt = 'Extract named entities explicitly present in the question and select key entities from them. Plan candidate reasoning paths using entity/relation sequences; unknown intermediate entities may be represented by their requested type. Do not invent factual answers. Return one JSON object only: {{"entities": ["ENTITY"], "key": ["ENTITY"], "paths": [["ENTITY", "RELATION", "TYPE"]]}}. Use uppercase labels.\nQuestion: {question}'
