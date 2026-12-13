query_score_prompt_base = 'Verify whether the answer is fully supported by retrieved evidence across every required reasoning hop. Planning paths are hypotheses, not evidence. A short answer does not need to show its reasoning. Return only {{"questions": ["YES"]}} if supported, otherwise {{"questions": ["NO"]}}. Do not add explanations.\nQuestion: {question}\nPlanning paths: {path}\nEvidence: {info}\nAnswer: {answer}'

query_score_prompt_base_Chinese = '核对答案是否由检索证据支持，并覆盖问题所需的每一步推理。规划路径不是事实证据，短答案不要求展示推理。支持时仅返回 {{"questions": ["YES"]}}，否则仅返回 {{"questions": ["NO"]}}，不解释。\n问题：{question}\n规划路径：{path}\n证据：{info}\n答案：{answer}'


query_score_prompt = """
Given a main question, an answer to be evaluated, a reference planning path, and a relevant retrieved text.

Please perform the following tasks:
1. Analyze the question. For simple questions, you can judge directly. For complex multi-step reasoning questions, you first need to break them down into sub-questions.
2. Determine whether the retrieved information contains key evidence to support answering each sub-question.
3. Determine whether the provided answer was obtained through step-by-step reasoning.

If the requirements are met, you should only respond with {{"YES"}}. Otherwise, you need to respond with {{"NO"}} and explain the reason.

For example:
Question 1: In which city is the educational institution that the "Northern Colorado Bears" belong to located?
Answer to be judged: Greeley
Reference path: [city,Northern Colorado Bears, belong, educational institution, located]
Retrieved content: "Northern Colorado Bears, belongs to, University of Northern Colorado
        The Bears of Northern Colorado are the athletic teams representing the University of Northern Colorado, which participates in college athletics in Colorado.
        The University of Northern Colorado (UNC) is located in Greeley, Colorado, USA, and is a long-established public comprehensive university."
You should break down the question. Sub-question 1: Which educational institution owns the "Northern Colorado Bears"? Sub-question 2: In which city is this educational institution located?
Response: {{YES}}
Reason: Based on the available information, the answer to sub-question 1 is the University of Northern Colorado, and the answer to sub-question 2 is Greeley.


Question2: Which university did the artist of the "Country Nation World Tour" graduate from?
Answer to be evaluated: Brad Paisley
Reference planning path: [Country Nation World Tour, Artist, Graduated from, University]
Retrieved text: "Country Nation World Tour, Performer, Brad Paisley, Performed in, Winnipeg
        Country music is a genre of popular music with American national characteristics that originated in the Southern United States in the 1920s. Its roots stem from British folk ballads, and it is representative of American white folk music.
        Country music superstar Brad Paisley will headline the Friday night concert at the 2025 Grey Cup Festival in Winnipeg; he is set to perform on November 14th at the Canada Life Centre."
You should break down the question. Sub-question 1: Who is the artist that performed the "Country Nation World Tour"? Sub-question 2: Which university did this artist graduate from?
The correct response for this evaluation: 
{{NO,Reason: Based on the available information, Brad Paisley is the answer to sub-question 1, but there is no related information indicating the answer of sub-question 2.}}


##########
Actual Data:
##########
Question: {question}
Answer to be evaluated: {answer}
Reference planning path: {path}
Retrieved text: {info}

"""

query_score_prompt_Chinese = """
给定一个主要问题、一个需要评判的回答、一个参考规划路径、以及一段相关的检索文本。

请执行以下任务：
1. 分析问题。对于简单的题目，可以直接做出判断。对于需要多步推理的复杂题目，首先需要将其分解为若干个子问题。
2. 判断所获取的信息中是否包含能够支持回答每个子问题的关键证据。
3. 判断所提供的答案是否得到了现有证据的合理支持。

如果检索到的文本能够提供合理的证据来支持该答案的话，您仅需要回复{{"YES"}}。否则，您需要回复{{"NO"}}，并解释原因。

例如：
问题1："北科罗拉多熊队"所属的教育机构位于哪个城市？
等待判断的回答：格里利
参考路径：[北科罗拉多熊队, 所属教育机构, 所在城市]
检索内容："北科罗拉多熊队,属于,北科罗拉多大学
        科罗拉多州北部的熊是代表科罗拉多州格里利北科罗拉多大学的体育队，该大学是科罗拉多州的大学田径运动。
        北科罗拉多大学（University of Northern Colorado，简称UNC）位于美国科罗拉多州格里利市，是一所历史悠久的公立综合性大学。"
你应当拆分问题。子问题1：拥有"北科罗拉多熊队"的教育机构是哪所？ 子问题2：该教育机构位于哪个城市？
回复：{{YES}}
理由：从现有信息分析，足以完整回答整体问题，且答案"格里利"正确回复完整问题。

问题2："乡村国度世界巡回演唱会"的艺术家毕业于哪所大学？
等待判断的回答：布拉德·佩斯利
参考路径：[乡村国度世界巡回演唱会, 艺术家, 毕业于,大学]
检索内容："乡村国度世界巡回演唱会,表演者,布拉德·佩斯利,表演于,温尼伯
        乡村音乐（country music）是一种具有美国民族特色的流行音乐，于20世纪20年代兴起于美国南部，其根源来自英国民谣，是美国白人民族音乐代表。
        乡村音乐表演者布拉德·佩斯利将领衔在温尼伯举行的2025年格雷杯音乐节周五晚间演唱会，他将于11月14日在加拿大生活中心献艺。"
你应当拆分问题。子问题1：表演了"乡村国度世界巡回演唱会"的艺术家是谁？ 子问题2：该艺术家毕业于哪所大学？
针对该次判断的正确回复：{{NO}}
理由：从现有信息分析，布拉德·佩斯利是子问题1的答案，未有相关的信息指出布拉德·佩斯利的毕业学校名称。因此提供的检索文本不足以回答整体问题，且答案也只能回答部分问题。


##########
实际数据： 
########## 
问题：{question}
等待判断的回答：{answer}
参考规划路径：{path}
检索文本：{info}

"""

