# 添加新任务/数据集指南

本文档详细说明如何向ChemHAS框架添加新的任务和数据集。

---

## 📋 概述

向系统添加新任务需要修改 **4个核心文件** 和准备 **数据集**。

**示例参考：** `MATH-500` 任务的实现（分支：`experiment/general-domain-llm-stacking`）

---

## 🗂️ 需要修改的文件清单

| 文件 | 作用 | 修改难度 |
|------|------|---------|
| `Stacking_agent/utils.py` | 定义任务查询和描述 | ⭐ 简单 |
| `main.py` | 添加任务处理逻辑 | ⭐⭐ 中等 |
| `Stacking_agent/warmup.py` | 添加warmup测试逻辑 | ⭐⭐⭐ 较难 |
| `Stacking_agent/Stacking.py` | 添加stacking测试逻辑 | ⭐⭐⭐ 较难 |

---

## 📝 详细步骤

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

**位置：** `task2query()` 函数

**作用：** 定义任务的查询prompt和工具描述

#### 修改代码

在 `task2query()` 函数中添加新的 `elif` 分支：

```python
def task2query(task:str):
    if task == "Molecule_Design":
        query="..."
    elif task == "Molecule_captioning":
        query="..."
    # ===== 在此处添加新任务 =====
    elif task == "<YOUR_TASK_NAME>":
        query = "<YOUR_TASK_QUERY_PROMPT>"
    # ===========================
    elif 'MolecularPropertyPrediction' in task:
        ...

    description = "Input the original complete question ,returns the answer..."
    return query, description
```

#### 模板

```python
elif task == "MATH-500":
    query = "Solve the following mathematics problem. Provide only the final answer without showing work or explanation.\nProblem: "
```

**注意事项：**
- `query` 最后应该以字段分隔符结尾（如 `: ` 或 `\n`）
- Prompt应该清晰说明任务要求
- 不要在这里修改 `description`（保持通用）

---

### Step 3: 修改 `main.py`

**位置：** 任务处理部分（约122-280行）

**作用：** 添加完整的训练和测试流程

#### 3.1 确定插入位置

在现有任务块之后，`MolecularPropertyPrediction` 之前插入：

```python
    elif task=='Molecule_captioning':
        # ... 现有代码 ...
        print(f"meteor: {calculate_avg(test_data,'meteor')}")

    # ===== 在此处添加新任务 =====
    elif task == '<YOUR_TASK_NAME>':
        # 新任务代码
    # ===========================

    elif "MolecularPropertyPrediction" in task:
        # ... 现有代码 ...
```

#### 3.2 代码模板

```python
elif task == '<YOUR_TASK_NAME>':
    # ========== 训练阶段 ==========
    if not no_train:
        with open(f'./Dataset/<YOUR_TASK_NAME>/train.json','r',encoding='utf-8') as f:
            train_data = json.load(f)
        result,_ = Stacking(tools=tools, top_n=topN, tool_number=tool_number,train_data=train_data,
                            train_data_number=train_data_number,task=task,query=task_query)._run()
        final_agent,wo = generator.generate(result[0]['tool'])
        print('\n\033[31m ----Final Results---- \033[0m\n')
        print(f"\033[34m The best performing task on the training set is {result[0]['tool']} , with a score of {result[0]['score']} . Next, we run it on the {task} task test set. \033[0m")

    # ========== 测试阶段 ==========
    with open('./Dataset/<YOUR_TASK_NAME>/test.json','r',encoding='utf-8') as f:
        test_data = json.load(f)

    # 确保结果目录存在
    os.makedirs(f"./Result/Stacking/{task}", exist_ok=True)

    for i in tqdm(test_data):
        start_time = time.time()

        # 提取输入和期望输出
        input_data = i['<input_field>']
        expected_output = i['<output_field>']

        # 构造查询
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
        metric_score = <YOUR_METRIC_FUNCTION>(final_answer, expected_output)
        print('Final answer: ' + final_answer)
        print('<METRIC_NAME>: ' + str(metric_score))
        i['<metric_name>'] = metric_score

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
    print(f"<METRIC_NAME>: {final_score}")
```

#### 3.3 实际示例（MATH-500）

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
        query = task_query + problem

        if not wo:
            final_answer,all_tokens= final_agent.test_run(query,debug=debug)
        else:
            final_answer,all_tokens = final_agent.wo_run(query)

        end_time = time.time()
        i['model_answer'] = final_answer
        i['all_tokens'] = all_tokens
        i['time']=round(end_time - start_time, 3)

        exact_match = calculate_exact(final_answer, answer)
        print('Final answer: ' + final_answer)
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

**位置：** `test()` 方法中的条件分支

**作用：** 在warmup阶段测试单个工具的性能

#### 4.1 修改条件判断

找到 `if self.task in [...]` 这一行（约41行），添加新任务：

```python
# 原代码
if self.task in ['Molecule_Design', 'Molecule_captioning']:

# 修改为（如果使用相同逻辑）
if self.task in ['Molecule_Design', 'Molecule_captioning', '<YOUR_TASK_NAME>']:
```

**或者** 添加新的 `elif` 分支（如果逻辑不同）。

#### 4.2 添加任务处理逻辑

如果需要独立的处理逻辑，在现有分支后添加：

```python
elif self.task == '<YOUR_TASK_NAME>':
    for index,i in enumerate(sample_data):
        # 提取数据字段
        input_data = i["<input_field>"]
        gold_answer = i["<output_field>"]

        # ⚠️ 重要：保存金标准答案到 gold_answer
        i["gold_answer"] = gold_answer

        # 构造查询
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
        metric = <YOUR_METRIC_FUNCTION>(final_answer, gold_answer)
        i["<metric_name>"] = metric
        score += metric
        time.sleep(5)

    score = score/len(sample_data)
```

#### 4.3 实际示例（MATH-500）

```python
elif self.task == 'MATH-500':
    for index,i in enumerate(sample_data):
        problem = i["problem"]
        gold_answer = i["answer"]
        # 保存金标准答案
        i["gold_answer"] = gold_answer
        query = self.task_query + problem

        if wo_agent:
            final_answer,all_tokens = tool[0].wo_run(query)
            agent = tool[0]
        else:
            final_answer, response, history,all_tokens = agent._run(query,[],debug=self.debug,index=index)

        # 保存到 "answer" 用于缓存
        i["answer"] = final_answer
        i['all_tokens'] = all_tokens

        exact_match = calculate_exact(final_answer, gold_answer)
        i["exact_match"] = exact_match
        score += exact_match
        time.sleep(5)
    score = score/len(sample_data)
```

---

### Step 5: 修改 `Stacking_agent/Stacking.py`

**位置：** `test()` 方法中的条件分支

**作用：** 在stacking阶段测试工具组合的性能

#### 5.1 修改条件判断

找到 `if self.task in [...]` 这一行（约35行），添加新任务：

```python
# 原代码
if self.task in ['Molecule_Design', 'Molecule_captioning']:

# 修改为（如果使用相同逻辑）
if self.task in ['Molecule_Design', 'Molecule_captioning', '<YOUR_TASK_NAME>']:
```

**或者** 添加新的 `elif` 分支。

#### 5.2 添加任务处理逻辑

如果需要独立的处理逻辑：

```python
elif self.task == '<YOUR_TASK_NAME>':
    for index, i in enumerate(tqdm(test_data)):
        # 提取数据字段
        input_data = i['<input_field>']
        gold_answer = i['<output_field>']

        # ⚠️ 重要：保存金标准答案
        i['gold_answer'] = gold_answer

        # 构造查询
        query = self.query + input_data

        # 运行agent
        final_answer, response, history,all_tokens = test_agent._run(query,[],debug=self.debug,index=index)

        # ⚠️ 重要：保存到 "answer" 用于缓存
        i['answer'] = final_answer
        i['all_tokens'] = all_tokens

        # 计算评估指标
        metric = <YOUR_METRIC_FUNCTION>(final_answer, gold_answer)
        i['<metric_name>'] = metric
        time.sleep(5)
        score += metric

    score = score/len(test_data)
```

#### 5.3 实际示例（MATH-500）

```python
elif self.task == 'MATH-500':
    for index, i in enumerate(tqdm(test_data)):
        problem = i['problem']
        gold_answer = i['answer']
        i['gold_answer'] = gold_answer
        query = self.query + problem

        final_answer, response, history,all_tokens = test_agent._run(query,[],debug=self.debug,index=index)
        i['answer'] = final_answer
        i['all_tokens'] = all_tokens

        exact_match = calculate_exact(final_answer, gold_answer)
        i['exact_match'] = exact_match
        time.sleep(5)
        score += exact_match

    score = score/len(test_data)
```

---

## ⚠️ 重要注意事项

### 1. 缓存机制 - 必须正确实现！

在warmup和stacking阶段，必须遵循以下规则：

```python
# ✅ 正确做法
gold_answer = i["<output_field>"]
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

如果原始数据没有 `"answer"` 字段（如Molecule_captioning），可以直接：
1. 用模型输出写入 `"answer"`

### 3. 测试阶段字段命名

在 `main.py` 的测试阶段，可以使用任意字段名（不涉及缓存）：

```python
# main.py 测试阶段可以这样写
i['model_answer'] = final_answer  # 不会影响缓存
i['answer'] = expected_output     # 保留原始答案
```

### 4. 评估指标选择

选择合适的评估指标：

| 任务类型 | 推荐指标 | 函数 |
|---------|---------|------|
| 精确匹配 | Exact Match | `calculate_exact()` |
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
  - [ ] `main.py`: 添加完整的训练和测试流程
  - [ ] `warmup.py`: 添加warmup逻辑，正确处理缓存
  - [ ] `Stacking.py`: 添加stacking逻辑，正确处理缓存

- [ ] **缓存机制**
  - [ ] warmup中保存 `gold_answer` 和 `answer`
  - [ ] stacking中保存 `gold_answer` 和 `answer`
  - [ ] 评估时使用 `gold_answer`

- [ ] **语法检查**
  - [ ] 运行 `python3 -m py_compile <file>.py` 无错误

- [ ] **功能测试**
  - [ ] 创建测试文件 `test/test_<task>.py`
  - [ ] 测试数据加载
  - [ ] 测试评估指标
  - [ ] 测试缓存机制

---

## 📚 参考示例

### 简单任务示例：MATH-500

**特点：**
- 精确匹配评估
- 数据字段有命名冲突（`answer`）
- 需要特殊处理缓存

**查看代码：**
- Branch: `experiment/general-domain-llm-stacking`
- Commit: `14135ff`

### 复杂任务示例：Molecule_captioning

**特点：**
- 多指标评估（BLEU, ROUGE, METEOR）
- 数据字段无冲突
- 标准缓存处理

**查看代码：**
- Branch: `main`
- File: `main.py` (Lines 122-171)

---

## 🐛 常见问题

### Q1: 为什么Agent_tool报 KeyError: 'answer'？

**原因：** warmup/stacking阶段没有保存 `i["answer"] = final_answer`

**解决：** 检查warmup.py和Stacking.py，确保保存了 `answer` 字段

### Q2: 为什么评估分数总是0？

**原因：** 评估时使用了被覆盖的 `i["answer"]` 而不是 `i["gold_answer"]`

**解决：** 使用 `gold_answer` 进行评估

### Q3: 如何调试缓存机制？

在warmup/stacking后打印数据：
```python
print(f"Gold: {i['gold_answer']}")
print(f"Model: {i['answer']}")
print(f"Match: {calculate_exact(i['answer'], i['gold_answer'])}")
```

### Q4: 测试阶段很慢，怎么办？

- 减少 `train_data_number` 参数
- 使用 `--no_train` 跳过训练阶段
- 减少 `time.sleep()` 延迟（注意API限流）

---

## 📞 需要帮助？

如果遇到问题：
1. 检查本文档的验证清单
2. 参考 MATH-500 示例代码
3. 检查 `test/` 目录下的测试文件
4. 查看 commit历史中的修改记录

---

**最后更新：** 2025-11-09
**维护者：** Yitong Li
