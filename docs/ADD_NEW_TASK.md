# 添加新任务/数据集指南

本文档详细说明如何向ChemHAS框架添加新的任务和数据集。

---

## 📋 概述

向系统添加新任务需要修改 **5个核心文件** 和准备 **数据集**。

**示例参考：** `MATH-500` 任务的实现（分支：`experiment/general-domain-llm-stacking`）

---

## 🗂️ 需要修改的文件清单

| 文件 | 作用 | 修改难度 | 是否必须 |
|------|------|---------|---------|
| `Stacking_agent/utils.py` | 定义任务查询模板和描述 | ⭐ 简单 | ✅ 必须 |
| `main.py` | 添加任务处理逻辑和设置 | ⭐⭐ 中等 | ✅ 必须 |
| `Stacking_agent/warmup.py` | 添加warmup测试逻辑 | ⭐⭐⭐ 较难 | ✅ 必须 |
| `Stacking_agent/Stacking.py` | 添加stacking测试逻辑 | ⭐⭐⭐ 较难 | ✅ 必须 |
| `Stacking_agent/Tool.py` | 添加自动格式化逻辑 | ⭐⭐ 中等 | ⚠️ 可选 |

---

## 📝 详细步骤

### Step 0: 理解核心概念

#### 0.1 查询模板系统（重要！）

框架支持两种查询模板：

| 模板类型 | 用途 | 调用者 |
|---------|------|--------|
| **简单模板** (str) | 单一prompt，适用于所有调用场景 | Molecule_Design, Molecule_captioning 等 |
| **双模板** (dict) | 区分agent和tool调用，适用于复杂任务 | MATH-500 等 |

**双模板示例（MATH-500）：**

```python
# utils.py:383-401
query = {
    "query_template_tool": "Solve step by step...",      # 调用原始工具时使用
    "query_template_agent": "Solve and provide...",      # 调用Agent_tool时使用
    "answer_pattern": r"(?i)Answer\s*:\s*([^\n]+)"      # 答案提取正则
}
```

**为什么需要双模板？**

```
场景1: main.py 直接调用 Llama_70B (Layer 0)
   → 使用 query_template_tool（简单指令）

场景2: 上层Agent调用 Agent_tool([Llama_70B]) (Layer 1+)
   → 使用 query_template_agent（包含ReAct指令）
```

#### 0.2 自动格式化机制

从 MATH-500 开始，框架支持**自动query格式化**：

```python
# Tool.py:31-63
def _format_query_if_needed(self, query: str, is_agent: bool) -> str:
    """
    当上层agent调用下层tool时，自动格式化query
    - 检测任务类型 (task_name)
    - 根据调用对象类型 (is_agent) 选择模板
    - 避免重复格式化
    """
```

**对于简单任务（Molecule_Design等）：** 无需实现自动格式化
**对于复杂任务（MATH-500等）：** 建议在 Tool.py 中添加格式化逻辑

---

### Step 1: 准备数据集

#### 1.1 数据格式

创建 `Dataset/<TASK_NAME>/` 目录，包含：
- `train.json` - 训练数据
- `test.json` - 测试数据

**数据格式要求：**
```json
[
    {
        "<input_field>": "输入内容",
        "<output_field>": "期望输出"
    },
    ...
]
```

**示例（MATH-500）：**
```json
[
    {
        "problem": "What is 2+2?",
        "answer": "4"
    },
    ...
]
```

**示例（Molecule_captioning）：**
```json
[
    {
        "SMILES": "CC(C)C...",
        "description": "The molecule is..."
    },
    ...
]
```

#### 1.2 数据量建议
- **训练集**: 100-500 样本
- **测试集**: 100-500 样本

---

### Step 2: 修改 `Stacking_agent/utils.py`

**位置：** `task2query()` 函数（约377-419行）

**作用：** 定义任务的查询prompt和工具描述

#### 2.1 选择模板类型

**类型A：简单模板（字符串）**
- 适用于：输入简单、不需区分调用场景
- 示例：Molecule_Design, Molecule_captioning

```python
elif task == "YOUR_SIMPLE_TASK":
    query = "Your task instruction here:\n"
```

**类型B：双模板（字典）**
- 适用于：复杂指令、需要区分agent/tool调用
- 示例：MATH-500

```python
elif task == "YOUR_COMPLEX_TASK":
    QUERY_TEMPLATE_TOOL = """
    Simple instruction for direct tool call.

    {Question}

    Output format: ...
    """.strip()

    QUERY_TEMPLATE_AGENT = """
    Complex instruction for agent framework.
    When outputting Final Answer, include both reasoning and answer.

    {Question}

    Output format: ...
    """.strip()

    ANSWER_PATTERN = r"your_regex_pattern"

    query = {
        "query_template_tool": QUERY_TEMPLATE_TOOL,
        "query_template_agent": QUERY_TEMPLATE_AGENT,
        "answer_pattern": ANSWER_PATTERN
    }
```

#### 2.2 实际示例对比

**简单模板（Molecule_Design）：**
```python
elif task == "Molecule_Design":
    query = "Question: Please try to infer the SMILES of this molecule:\nDescription:"
```

**双模板（MATH-500）：**
```python
elif task == "MATH-500":
    QUERY_TEMPLATE_TOOL = """
Solve the following math problem step by step. The last line of your response should be of the form Answer: $ANSWER (without quotes) where $ANSWER is the answer to the problem.

{Question}

Remember to put your answer on its own line after "Answer:", and you do not need to use a \\boxed command.
""".strip()

    QUERY_TEMPLATE_AGENT = """
Solve the following math problem. Once you think you have finished and are going to output `Final Answer: $FINAL_ANSWER`, the $FINAL_ANSWER should include both the detailed solution and the single answer (usually number or expression). The last line of $FINAL_ANSWER should be of the form Answer: $ANSWER (without quotes) where $ANSWER is the single answer to the problem.

{Question}

Remember to put your answer on its own line after "Answer:", and you do not need to use a \\boxed command.
""".strip()

    ANSWER_PATTERN = r"(?i)Answer\s*:\s*([^\n]+)"

    query = {
        "query_template_tool": QUERY_TEMPLATE_TOOL,
        "query_template_agent": QUERY_TEMPLATE_AGENT,
        "answer_pattern": ANSWER_PATTERN
    }
```

#### 2.3 最后记得保持 description 不变

```python
description = "Input the original complete question ,returns the answer. Note:1.the results returned by this tool may not necessarily be correct. 2.The input question try to be the same with the original complete question."

return query, description
```

**注意事项：**
- `query` 简单模板最后应该以字段分隔符结尾（如 `: ` 或 `\n`）
- `query` 双模板必须包含 `{Question}` 占位符
- Prompt应该清晰说明任务要求
- 不要修改 `description`（保持通用）

---

### Step 3: 修改 `main.py`

**位置：** 任务处理部分（约66-315行）

**作用：** 添加完整的训练和测试流程，设置全局配置

#### 3.1 设置全局配置（重要！）

在 `main.py:58-61` 中，任务配置是自动设置的：

```python
task_query, task_description = task2query(task)
Agent_tool.set_description(task_description)
Agent_tool.set_task_name(task)
Agent_tool.set_task_query(task_query)  # ⚠️ 关键：设置task_query供自动格式化使用
```

**这段代码会自动处理你的新任务，无需修改！**

#### 3.2 确定插入位置

在现有任务块之后，`MolecularPropertyPrediction` 之前插入：

```python
    elif task=='Molecule_captioning':
        # ... 现有代码 ...
        print(f"meteor: {calculate_avg(test_data,'meteor')}")

    # ===== 在此处添加新任务 =====
    elif task == 'YOUR_TASK_NAME':
        # 新任务代码
    # ===========================

    elif "MolecularPropertyPrediction" in task:
        # ... 现有代码 ...
```

#### 3.3 代码模板

**类型A：简单模板任务**

```python
elif task == 'YOUR_SIMPLE_TASK':
    # ========== 训练阶段 ==========
    if not no_train:
        with open(f'./Dataset/YOUR_SIMPLE_TASK/train.json','r',encoding='utf-8') as f:
            train_data = json.load(f)
        result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                            train_data_number=train_data_number,task=task,query=task_query)._run()
        final_agent,wo = generator.generate(result[0]['tool'])
        print('\n\033[31m ----Final Results---- \033[0m\n')
        print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")

    # ========== 测试阶段 ==========
    with open('./Dataset/YOUR_SIMPLE_TASK/test.json','r',encoding='utf-8') as f:
        test_data = json.load(f)
    os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)

    for i in tqdm(test_data):
        start_time = time.time()

        # 提取输入和期望输出
        input_data = i['input_field']
        expected_output = i['output_field']

        # 构造查询（简单模板直接拼接）
        query = task_query + input_data

        # 运行agent
        if not wo:
            final_answer,all_tokens= final_agent.test_run(query,debug=debug)
        else:
            final_answer,all_tokens = final_agent.wo_run(query)

        end_time = time.time()

        # 保存结果
        i['model_answer'] = final_answer
        i['all_tokens'] = all_tokens
        i['time']=round(end_time - start_time, 3)

        # 计算评估指标
        metric_score = YOUR_METRIC_FUNCTION(final_answer, expected_output)
        print('Final answer: ' + final_answer)
        print('METRIC_NAME: ' + str(metric_score))
        i['metric_name'] = metric_score

        time.sleep(5)
        score += metric_score

        # 保存结果文件
        try:
            with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                json.dump(test_data,f,ensure_ascii=False,indent=4)
        except:
            with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                json.dump(test_data,f,ensure_ascii=False,indent=4)

    # 输出最终指标
    final_score = score/len(test_data)
    print(f"METRIC_NAME: {final_score}")
```

**类型B：双模板任务**

```python
elif task == 'YOUR_COMPLEX_TASK':
    # ========== 训练阶段 ==========
    if not no_train:
        with open(f'./Dataset/YOUR_COMPLEX_TASK/train.json','r',encoding='utf-8') as f:
            train_data = json.load(f)
        result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                            train_data_number=train_data_number,task=task,query=task_query)._run()
        final_agent,wo = generator.generate(result[0]['tool'])
        print('\n\033[31m ----Final Results---- \033[0m\n')
        print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")

    # ========== 测试阶段 ==========
    with open('./Dataset/YOUR_COMPLEX_TASK/test.json','r',encoding='utf-8') as f:
        test_data = json.load(f)
    os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)

    for i in tqdm(test_data):
        start_time = time.time()

        # 提取输入和期望输出
        input_data = i['input_field']
        expected_output = i['output_field']

        # 构造查询（双模板需要format）
        if not wo:
            query = task_query["query_template_agent"].format(Question=input_data)
            final_answer,all_tokens= final_agent.test_run(query,debug=debug)
        else:
            query = task_query["query_template_tool"].format(Question=input_data)
            final_answer,all_tokens = final_agent.wo_run(query)

        end_time = time.time()

        # 保存结果
        i['model_answer'] = final_answer
        i['all_tokens'] = all_tokens
        i['time']=round(end_time - start_time, 3)

        # 提取答案（如果有pattern）
        match = re.search(task_query["answer_pattern"], final_answer)
        extracted_answer = match.group(1) if match else None
        i["extracted_answer"] = extracted_answer

        # 计算评估指标
        metric_score = YOUR_METRIC_FUNCTION(extracted_answer, expected_output)
        print('Extracted Answer: ' + extracted_answer)
        print('METRIC_NAME: ' + str(metric_score))
        i['metric_name'] = metric_score

        time.sleep(5)
        score += metric_score

        # 保存结果文件
        try:
            with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                json.dump(test_data,f,ensure_ascii=False,indent=4)
        except:
            with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                json.dump(test_data,f,ensure_ascii=False,indent=4)

    # 输出最终指标
    final_score = score/len(test_data)
    print(f"METRIC_NAME: {final_score}")
```

#### 3.4 实际示例（MATH-500 - 双模板）

```python
elif task == 'MATH-500':
    if not no_train:
        with open(f'./Dataset/MATH-500/train.json','r',encoding='utf-8') as f:
            train_data = json.load(f)
        result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                            train_data_number=train_data_number,task=task,query=task_query)._run()
        final_agent,wo = generator.generate(result[0]['tool'])
        print('\n\033[31m ----Final Results---- \033[0m\n')
        print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")

    with open('./Dataset/MATH-500/test.json','r',encoding='utf-8') as f:
        test_data = json.load(f)
    os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)

    for i in tqdm(test_data):
        start_time = time.time()
        problem = i['problem']
        answer = i['answer']

        # 使用双模板
        if not wo:
            query = task_query["query_template_agent"].format(Question=problem)
            final_answer,all_tokens= final_agent.test_run(query,debug=debug)
        else:
            query = task_query["query_template_tool"].format(Question=problem)
            final_answer,all_tokens = final_agent.wo_run(query)

        end_time = time.time()
        i['model_answer'] = final_answer
        i['all_tokens'] = all_tokens
        i['time']=round(end_time - start_time, 3)

        # 提取答案
        match = re.search(task_query["answer_pattern"], final_answer)
        extracted_answer = match.group(1) if match else None
        i["extracted_answer"] = extracted_answer

        # 使用LLM as judge评估
        exact_match = 1.0 if llm_as_a_judge(answer, extracted_answer) else 0.0
        print('Exact Match: ' + str(exact_match))
        i['exact_match'] = exact_match

        time.sleep(5)
        score += exact_match

        try:
            with open(f"./Result/Stacking/{task}/{result[0]['tool']}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                json.dump(test_data,f,ensure_ascii=False,indent=4)
        except:
            with open(f"./Result/Stacking/{task}/{str(test_agent)}_{topN}_{tool_number}_{train_data_number}.json",'w',encoding='utf-8') as f:
                json.dump(test_data,f,ensure_ascii=False,indent=4)

    final_score = score/len(test_data)
    print(f"Exact Match Accuracy: {final_score}")
```

---

### Step 4: 修改 `Stacking_agent/warmup.py`

**位置：** `test()` 方法中的条件分支（约37-135行）

**作用：** 在warmup阶段测试单个工具的性能

#### 4.1 修改条件判断

找到 `if self.task in [...]` 这一行（约42行），添加新任务：

```python
# 原代码
if self.task in ['Molecule_Design', 'Molecule_captioning']:

# 修改为（如果使用相同逻辑）
if self.task in ['Molecule_Design', 'Molecule_captioning', 'YOUR_TASK']:
```

**或者** 添加新的 `elif` 分支（如果逻辑不同）。

#### 4.2 添加任务处理逻辑

**类型A：简单模板任务**

```python
elif self.task == 'YOUR_SIMPLE_TASK':
    for index,i in enumerate(sample_data):
        # 提取数据字段
        input_data = i["input_field"]
        gold_answer = i["output_field"]

        # ⚠️ 重要：保存金标准答案到 gold_answer
        i["gold_answer"] = gold_answer

        # 构造查询（简单模板直接拼接）
        query = self.task_query + input_data

        # 运行工具
        if wo_agent:
            final_answer,all_tokens = tool[0].wo_run(query)
            agent = tool[0]
        else:
            final_answer, response, history,all_tokens = agent._run(query,[],debug=self.debug,index=index)

        # ⚠️ 重要：保存模型输出到 answer（用于缓存）
        i["answer"] = final_answer
        i['all_tokens'] = all_tokens

        # 计算评估指标
        metric = YOUR_METRIC_FUNCTION(final_answer, gold_answer)
        i["metric_name"] = metric
        score += metric
        time.sleep(5)

    score = score/len(sample_data)
```

**类型B：双模板任务**

```python
elif self.task == 'YOUR_COMPLEX_TASK':
    for index,i in enumerate(sample_data):
        # 提取数据字段
        input_data = i["input_field"]
        gold_answer = i["output_field"]

        # ⚠️ 重要：保存金标准答案
        i["gold_answer"] = gold_answer

        # 构造查询（双模板需要format）
        if wo_agent:
            query = self.task_query["query_template_tool"].format(Question=input_data)
            final_answer,all_tokens = tool[0].wo_run(query)
            agent = tool[0]
        else:
            query = self.task_query["query_template_agent"].format(Question=input_data)
            final_answer, response, history,all_tokens = agent._run(query,[],debug=self.debug,index=index)

        # ⚠️ 重要：保存到 "answer" 用于缓存
        i["answer"] = final_answer
        i['all_tokens'] = all_tokens

        # 提取答案（如果有pattern）
        match = re.search(self.task_query["answer_pattern"], final_answer)
        extracted_answer = match.group(1) if match else None
        i["extracted_answer"] = extracted_answer

        # 计算评估指标
        metric = YOUR_METRIC_FUNCTION(extracted_answer, gold_answer)
        i["metric_name"] = metric
        score += metric
        time.sleep(5)

    score = score/len(sample_data)
```

#### 4.3 实际示例（MATH-500 - 双模板）

```python
elif self.task == 'MATH-500':
    for index,i in enumerate(sample_data):
        problem = i["problem"]
        gold_answer = i["answer"]
        # 保存金标准答案
        i["gold_answer"] = gold_answer

        # 使用双模板
        if wo_agent:
            query = self.task_query["query_template_tool"].format(Question=problem)
            final_answer,all_tokens = tool[0].wo_run(query)
            agent = tool[0]
        else:
            query = self.task_query["query_template_agent"].format(Question=problem)
            final_answer, response, history,all_tokens = agent._run(query,[],debug=self.debug,index=index)

        # 保存到 "answer" 用于缓存
        i["answer"] = final_answer
        i['all_tokens'] = all_tokens

        # 提取答案
        match = re.search(self.task_query["answer_pattern"], final_answer)
        extracted_answer = match.group(1) if match else None
        i["extracted_answer"] = extracted_answer

        # 使用LLM as judge评估
        exact_match = 1.0 if llm_as_a_judge(gold_answer, extracted_answer) else 0.0
        i["exact_match"] = exact_match
        score += exact_match
        time.sleep(5)

    score = score/len(sample_data)
```

---

### Step 5: 修改 `Stacking_agent/Stacking.py`

**位置：** `test()` 方法中的条件分支（约40-116行）

**作用：** 在stacking阶段测试工具组合的性能

#### 5.1 修改条件判断

找到 `if self.task in [...]` 这一行（约45行），添加新任务：

```python
# 原代码
if self.task in ['Molecule_Design', 'Molecule_captioning']:

# 修改为（如果使用相同逻辑）
if self.task in ['Molecule_Design', 'Molecule_captioning', 'YOUR_TASK']:
```

**或者** 添加新的 `elif` 分支。

#### 5.2 添加任务处理逻辑

**类型A：简单模板任务**

```python
elif self.task == 'YOUR_SIMPLE_TASK':
    for index, i in enumerate(tqdm(test_data)):
        # 提取数据字段
        input_data = i['input_field']
        gold_answer = i['output_field']

        # ⚠️ 重要：保存金标准答案
        i['gold_answer'] = gold_answer

        # 构造查询（简单模板直接拼接）
        query = self.query + input_data

        # 运行agent
        final_answer, response, history,all_tokens = test_agent._run(query,[],debug=self.debug,index=index)

        # ⚠️ 重要：保存到 "answer" 用于缓存
        i['answer'] = final_answer
        i['all_tokens'] = all_tokens

        # 计算评估指标
        metric = YOUR_METRIC_FUNCTION(final_answer, gold_answer)
        i['metric_name'] = metric
        time.sleep(5)
        score += metric

    score = score/len(test_data)
```

**类型B：双模板任务**

```python
elif self.task == 'YOUR_COMPLEX_TASK':
    for index, i in enumerate(tqdm(test_data)):
        # 提取数据字段
        input_data = i['input_field']
        gold_answer = i['output_field']

        # ⚠️ 重要：保存金标准答案
        i['gold_answer'] = gold_answer

        # 构造查询（双模板使用agent模板）
        query = self.query["query_template_agent"].format(Question=input_data)

        # 运行agent
        final_answer, response, history,all_tokens = test_agent._run(query,[],debug=self.debug,index=index)

        # ⚠️ 重要：保存到 "answer" 用于缓存
        i['answer'] = final_answer
        i['all_tokens'] = all_tokens

        # 提取答案（如果有pattern）
        match = re.search(self.query["answer_pattern"], final_answer)
        extracted_answer = match.group(1) if match else None
        i["extracted_answer"] = extracted_answer

        # 计算评估指标
        metric = YOUR_METRIC_FUNCTION(extracted_answer, gold_answer)
        i['metric_name'] = metric
        time.sleep(5)
        score += metric

    score = score/len(test_data)
```

#### 5.3 实际示例（MATH-500 - 双模板）

```python
elif self.task == 'MATH-500':
    for index, i in enumerate(tqdm(test_data)):
        problem = i['problem']
        gold_answer = i['answer']
        # 保存金标准答案
        i['gold_answer'] = gold_answer

        # 使用agent模板
        query = self.query["query_template_agent"].format(Question=problem)

        # 运行agent
        final_answer, response, history,all_tokens = test_agent._run(query,[],debug=self.debug,index=index)

        # 保存到 "answer" 用于缓存
        i['answer'] = final_answer
        i['all_tokens'] = all_tokens

        # 提取答案
        match = re.search(self.query["answer_pattern"], final_answer)
        extracted_answer = match.group(1) if match else None
        i["extracted_answer"] = extracted_answer

        # 使用LLM as judge评估
        exact_match = 1.0 if llm_as_a_judge(gold_answer, extracted_answer) else 0.0
        i['exact_match'] = exact_match
        time.sleep(5)
        score += exact_match

    score = score/len(test_data)
```

---

### Step 6: （可选）修改 `Stacking_agent/Tool.py`

**⚠️ 仅对双模板任务必要！简单模板任务可跳过此步骤。**

**位置：** `_format_query_if_needed()` 方法（约31-63行）

**作用：** 实现自动query格式化，处理嵌套调用场景

#### 6.1 为什么需要自动格式化？

在嵌套调用场景中，上层agent可能只传递原始问题，不会使用完整模板：

```python
# 上层agent决定调用下层工具
Action: YOUR_TASK_Tool_1
Action Input: {"query": "What is 2+2?"}  # ← 没有完整模板！

# 如果没有自动格式化，下层工具收到的是：
query = "What is 2+2?"  # ← 缺少指令

# 有了自动格式化，下层工具收到的是：
query = "Solve the following... What is 2+2?"  # ← 完整模板
```

#### 6.2 修改代码

在 `_format_query_if_needed()` 方法中添加新任务的格式化逻辑：

```python
def _format_query_if_needed(self, query: str, is_agent: bool) -> str:
    """
    Auto-format query if it's not already formatted.
    """
    try:
        from .tools import Agent_tool
        task_name = Agent_tool.task_name
        task_query = Agent_tool.task_query

        # Check if already formatted (avoid double formatting)
        if query.strip().startswith("YOUR_TASK_INSTRUCTION_PREFIX"):
            return query

        # Handle MATH-500 task
        if task_name == 'MATH-500':
            if is_agent:
                return task_query["query_template_agent"].format(Question=query)
            else:
                return task_query["query_template_tool"].format(Question=query)

        # ===== 在此处添加新任务 =====
        elif task_name == 'YOUR_COMPLEX_TASK':
            # 检查是否已格式化（根据你的模板特征）
            if query.strip().startswith("Your instruction prefix"):
                return query

            # 根据调用类型选择模板
            if is_agent:
                return task_query["query_template_agent"].format(Question=query)
            else:
                return task_query["query_template_tool"].format(Question=query)
        # ===========================

        else:
            return query
    except Exception:
        return query
```

#### 6.3 完整示例

```python
def _format_query_if_needed(self, query: str, is_agent: bool) -> str:
    """
    Auto-format query if it's not already formatted.
    This ensures nested tool calls receive properly formatted queries.

    Args:
        query: The query string to format
        is_agent: True if calling an Agent_tool, False if calling a raw tool
    """
    try:
        from .tools import Agent_tool
        task_name = Agent_tool.task_name
        task_query = Agent_tool.task_query

        # Check if already formatted (avoid double formatting)
        if query.strip().startswith("Solve the following"):
            return query

        if task_name == 'MATH-500':
            if is_agent:
                return task_query["query_template_agent"].format(Question=query)
            else:
                return task_query["query_template_tool"].format(Question=query)
        else:
            return query
    except Exception:
        return query
```

#### 6.4 何时需要修改此文件？

| 场景 | 是否需要修改 Tool.py |
|------|---------------------|
| 简单模板任务（Molecule_Design等） | ❌ 不需要 |
| 双模板任务 + 只有Layer 0 | ❌ 不需要（不会嵌套调用） |
| 双模板任务 + 有Layer 1+ | ✅ 需要（会有嵌套调用） |

---

## ⚠️ 重要注意事项

### 1. 缓存机制 - 必须正确实现！

在warmup和stacking阶段，必须遵循以下规则：

```python
# ✅ 正确做法
gold_answer = i["output_field"]
i["gold_answer"] = gold_answer      # 保存金标准
i["answer"] = final_answer          # 保存模型输出（用于Agent_tool缓存）

# 评估时使用 gold_answer
metric = calculate_metric(final_answer, gold_answer)
```

```python
# ❌ 错误做法（会导致缓存失效）
i["model_answer"] = final_answer    # Agent_tool期望读取 "answer" 字段
```

**原因：** `Agent_tool._run()` 从 `self.data[index]["answer"]` 读取缓存数据。

### 2. 数据字段命名冲突

如果原始数据已经有 `"answer"` 字段（如MATH-500），必须：
1. 先保存到 `"gold_answer"`
2. 再用模型输出覆盖 `"answer"`

```python
# 正确处理命名冲突
gold_answer = i["answer"]        # 原始数据的answer
i["gold_answer"] = gold_answer   # 保存金标准
i["answer"] = final_answer       # 覆盖为模型输出
```

如果原始数据没有 `"answer"` 字段（如Molecule_captioning），可以直接：
1. 用模型输出写入 `"answer"`

```python
# 无冲突时
i["answer"] = final_answer
```

### 3. 测试阶段字段命名

在 `main.py` 的测试阶段，可以使用任意字段名（不涉及缓存）：

```python
# main.py 测试阶段可以这样写
i['model_answer'] = final_answer  # 不会影响缓存
i['gold_answer'] = expected_output # 保留原始答案
```

### 4. 双模板的template选择规则

| 场景 | 使用模板 | 位置 |
|------|---------|------|
| warmup - wo_agent=True | `query_template_tool` | warmup.py |
| warmup - wo_agent=False | `query_template_agent` | warmup.py |
| stacking - 所有情况 | `query_template_agent` | Stacking.py |
| main.py测试 - wo=False | `query_template_agent` | main.py |
| main.py测试 - wo=True | `query_template_tool` | main.py |
| 嵌套调用 - is_agent=True | `query_template_agent` | Tool.py (自动) |
| 嵌套调用 - is_agent=False | `query_template_tool` | Tool.py (自动) |

### 5. 评估指标选择

选择合适的评估指标：

| 任务类型 | 推荐指标 | 函数 |
|---------|---------|------|
| 精确匹配 | Exact Match | `calculate_exact()` |
| LLM判断 | LLM as Judge | `llm_as_a_judge()` |
| 文本生成 | BLEU, ROUGE, METEOR | `calculate_BLEU()`, `calculate_rouge()`, `calculate_meteor()` |
| 二分类 | Accuracy, F1 | `accuracy_score()`, `f1_score()` |
| 序列相似度 | Edit Distance | `calculate_dis()` |

---

## ✅ 验证清单

添加完成后，按以下清单验证：

- [ ] **数据集准备**
  - [ ] `Dataset/<TASK>/train.json` 存在且格式正确
  - [ ] `Dataset/<TASK>/test.json` 存在且格式正确
  - [ ] 数据字段命名清晰（避免与 `answer` 冲突）

- [ ] **代码修改**
  - [ ] `utils.py`: 添加 `task2query()` 分支
  - [ ] `utils.py`: 确定使用简单模板还是双模板
  - [ ] `main.py`: 添加完整的训练和测试流程
  - [ ] `main.py`: 双模板正确使用 `.format(Question=...)`
  - [ ] `warmup.py`: 添加warmup逻辑，正确处理缓存
  - [ ] `warmup.py`: 双模板区分wo_agent的template选择
  - [ ] `Stacking.py`: 添加stacking逻辑，正确处理缓存
  - [ ] `Stacking.py`: 双模板使用agent template
  - [ ] `Tool.py`: （可选）添加自动格式化逻辑

- [ ] **缓存机制**
  - [ ] warmup中保存 `gold_answer` 和 `answer`
  - [ ] stacking中保存 `gold_answer` 和 `answer`
  - [ ] 评估时使用 `gold_answer`
  - [ ] 处理了原始数据中的 `answer` 字段冲突

- [ ] **语法检查**
  - [ ] 运行 `python3 -m py_compile Stacking_agent/utils.py` 无错误
  - [ ] 运行 `python3 -m py_compile main.py` 无错误
  - [ ] 运行 `python3 -m py_compile Stacking_agent/warmup.py` 无错误
  - [ ] 运行 `python3 -m py_compile Stacking_agent/Stacking.py` 无错误

- [ ] **功能测试**
  - [ ] 创建测试文件 `test/test_<task>.py`
  - [ ] 测试数据加载
  - [ ] 测试评估指标
  - [ ] 测试缓存机制
  - [ ] 测试双模板格式化（如适用）

---

## 📚 参考示例

### 简单模板示例：Molecule_captioning

**特点：**
- 字符串模板
- 直接拼接query
- 多指标评估（BLEU, ROUGE, METEOR）
- 数据字段无冲突

**查看代码：**
- Branch: `main`
- Files:
  - `main.py` (Lines 122-171)
  - `Stacking_agent/warmup.py` (Lines 42-65)
  - `Stacking_agent/Stacking.py` (Lines 45-62)
  - `Stacking_agent/utils.py` (Line 381)

### 双模板示例：MATH-500

**特点：**
- 字典模板（query_template_agent, query_template_tool）
- 需要format()调用
- LLM as judge评估
- 数据字段有命名冲突（`answer`）
- 实现了自动格式化
- 需要特殊处理缓存

**查看代码：**
- Branch: `experiment/general-domain-llm-stacking`
- Files:
  - `Stacking_agent/utils.py` (Lines 383-401)
  - `main.py` (Lines 173-215)
  - `Stacking_agent/warmup.py` (Lines 67-91)
  - `Stacking_agent/Stacking.py` (Lines 64-83)
  - `Stacking_agent/Tool.py` (Lines 31-63)
- Commits:
  - Initial: `b85c31b` (Add MATH-500 dataset)
  - Auto-formatting: `latest` (Add query auto-formatting)

---

## 🐛 常见问题

### Q1: 为什么Agent_tool报 KeyError: 'answer'？

**原因：** warmup/stacking阶段没有保存 `i["answer"] = final_answer`

**解决：** 检查warmup.py和Stacking.py，确保保存了 `answer` 字段

### Q2: 为什么评估分数总是0？

**原因：** 评估时使用了被覆盖的 `i["answer"]` 而不是 `i["gold_answer"]`

**解决：** 使用 `gold_answer` 进行评估

### Q3: 双模板任务中query没有被格式化？

**原因：** 忘记调用 `.format(Question=...)`

**解决：**
```python
# ✅ 正确
query = task_query["query_template_agent"].format(Question=problem)

# ❌ 错误
query = task_query["query_template_agent"] + problem
```

### Q4: 嵌套调用时下层工具收到的query格式不对？

**原因：** 没有实现 Tool.py 中的自动格式化逻辑

**解决：** 在 `Tool.py:_format_query_if_needed()` 中添加你的任务

### Q5: 如何调试缓存机制？

在warmup/stacking后打印数据：
```python
print(f"Gold: {i['gold_answer']}")
print(f"Model: {i['answer']}")
print(f"Match: {calculate_exact(i['answer'], i['gold_answer'])}")
```

### Q6: 测试阶段很慢，怎么办？

- 减少 `train_data_number` 参数
- 使用 `--no_train` 跳过训练阶段
- 减少 `time.sleep()` 延迟（注意API限流）

### Q7: 简单模板和双模板如何选择？

| 特征 | 简单模板 | 双模板 |
|------|---------|--------|
| 任务复杂度 | 简单输入输出 | 复杂推理任务 |
| ReAct指令 | 不需要区分 | 需要区分agent/tool |
| 嵌套调用 | 少或无 | 多层嵌套 |
| 答案提取 | 直接使用 | 需要pattern提取 |
| 示例 | Molecule_Design | MATH-500 |

---

## 📞 需要帮助？

如果遇到问题：
1. 检查本文档的验证清单
2. 参考 MATH-500 或 Molecule_captioning 示例代码
3. 检查 `test/` 目录下的测试文件
4. 查看 commit历史中的修改记录
5. 对比简单模板和双模板的实现差异

---

## 📌 快速参考

### 添加简单模板任务（5步）

1. **utils.py**: 添加 `elif task == "YOUR_TASK": query = "..."`
2. **main.py**: 复制简单模板代码块，修改任务名和字段
3. **warmup.py**: 添加到 `if self.task in [...]` 或新增 `elif`
4. **Stacking.py**: 添加到 `if self.task in [...]` 或新增 `elif`
5. **测试**: 运行 `python main.py --Task YOUR_TASK ...`

### 添加双模板任务（6步）

1. **utils.py**: 添加带 `{Question}` 占位符的双模板字典
2. **main.py**: 复制双模板代码块，使用 `.format(Question=...)`
3. **warmup.py**: 添加 `elif` 分支，区分 wo_agent 的模板选择
4. **Stacking.py**: 添加 `elif` 分支，使用 agent模板
5. **Tool.py**: 在 `_format_query_if_needed()` 中添加自动格式化
6. **测试**: 运行 `python main.py --Task YOUR_TASK ...`

---

**最后更新：** 2025-11-12
**维护者：** Yitong Li
**文档版本：** 2.0 (添加双模板系统和自动格式化说明)
