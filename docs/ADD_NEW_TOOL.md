# 添加新工具指南

本文档详细说明如何向ChemHAS框架添加新的工具（Tool）。

---

## 📋 概述

向系统添加新工具需要修改 **3个核心文件** 和创建 **1个新文件**。

**示例参考：** `DeepseekR1DistillLlama70B` 工具的实现（分支：`experiment/general-domain-llm-stacking`）

---

## 🗂️ 需要修改的文件清单

| 文件 | 作用 | 修改难度 |
|------|------|---------|
| `Stacking_agent/tools/<ToolName>.py` | 新建工具类 | ⭐⭐ 中等 |
| `Stacking_agent/tools/__init__.py` | 导入新工具 | ⭐ 简单 |
| `Stacking_agent/generator.py` | 注册工具到生成器 | ⭐ 简单 |

---

## 📝 详细步骤

### Step 1: 创建工具类文件

在 `Stacking_agent/tools/` 目录下创建新的Python文件，文件名应与工具类名一致。

#### 1.1 文件命名规范

- 文件名使用大驼峰命名法（PascalCase）
- 例如：`DeepseekR1DistillLlama70B.py`、`Llama.py`、`TextChemT5.py`

#### 1.2 基本工具类模板

所有工具必须实现以下核心方法和属性：

```python
class ToolName():
    name: str = "ToolName"  # 工具名称
    description: str = "工具描述"  # 工具功能描述

    def __init__(self, **tool_args):
        super(ToolName, self).__init__()

    def _run(self, query: str, **tool_args) -> str:
        """核心执行方法：处理查询并返回结果"""
        # 实现工具的核心逻辑
        result = process_query(query)
        return result

    def __str__(self):
        return "ToolName"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        """无Agent模式执行：直接调用工具，返回结果和token数"""
        try:
            result = process_query(query)
            tokens = 0  # 如果能获取token数，这里返回实际值
            return result, tokens
        except:
            return "Error", 0
```

#### 1.3 工具类型

根据工具的类型，有不同的实现方式：

##### A. LLM API工具（如 DeepseekR1DistillLlama70B、Llama）

通过API调用大语言模型。

**完整示例：**

```python
from openai import OpenAI
from dotenv import load_dotenv
import os
from pathlib import Path

# 加载环境变量
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(env_path)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("Please set your OPENROUTER_API_KEY in file .env")


def get_model_response(query):
    """API调用函数"""
    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
    )

    try:
        completion = client.chat.completions.create(
            model="your-model-name",  # 替换为实际模型名
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Note: Please only output the final answer, no other information and explaination."},
                {"role": "user", "content": query + "\nNote: Please only output the final answer, no other information and explaination."}
            ],
            stream=False
        )

        return completion.choices[0].message.content

    except Exception as e:
        print(f"Error calling API: {e}")
        return "Error"


class YourLLMTool():
    name: str = "YourLLMTool"
    description: str = "Input the question, returns answers using Your LLM model. Note: Please only output the final answer, no other information and explanation."

    def __init__(self, **tool_args):
        super(YourLLMTool, self).__init__()

    def _run(self, query: str, **tool_args) -> str:
        return get_model_response(query)

    def __str__(self):
        return "YourLLMTool"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        try:
            return get_model_response(query), 0
        except:
            return "Error", 0
```

**关键要点：**
- 使用单独的函数（如 `get_model_response`）封装API调用
- `_run` 和 `wo_run` 都应该调用同一个核心函数
- 在system prompt中强调"只输出最终答案"
- 异常处理返回 "Error"

##### B. 本地模型工具（如 TextChemT5、MolXPT）

加载本地Transformer模型。

**示例框架：**

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

class YourLocalModelTool():
    name: str = "YourLocalModelTool"
    description: str = "工具描述"

    def __init__(self, **tool_args):
        super(YourLocalModelTool, self).__init__()
        self.model_path = "path/to/pretrained/model"
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_model(self):
        """延迟加载模型"""
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path)
            self.model.to(self.device)

    def _run(self, query: str, **tool_args) -> str:
        self.load_model()

        # 处理输入
        inputs = self.tokenizer(query, return_tensors="pt").to(self.device)

        # 模型推理
        outputs = self.model.generate(**inputs, max_length=512)

        # 解码输出
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return result

    def __str__(self):
        return "YourLocalModelTool"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        try:
            result = self._run(query)
            return result, 0
        except Exception as e:
            print(f"Error: {e}")
            return "Error", 0
```

**关键要点：**
- 使用延迟加载（lazy loading）避免启动时内存占用
- 检测并使用GPU（如果可用）
- 适当设置 `max_length` 等生成参数

##### C. API工具（如 SMILES2Description、Name2SMILES）

调用外部API服务。

**示例框架：**

```python
import requests
import time

class YourAPITool():
    name: str = "YourAPITool"
    description: str = "工具描述"

    def __init__(self, **tool_args):
        super(YourAPITool, self).__init__()
        self.api_url = "https://api.example.com/endpoint"
        self.api_key = "your-api-key"  # 从环境变量读取

    def _run(self, query: str, **tool_args) -> str:
        try:
            # 构建API请求
            response = requests.get(
                self.api_url,
                params={"query": query},
                headers={"Authorization": f"Bearer {self.api_key}"}
            )

            if response.status_code == 200:
                result = response.json()
                return str(result['data'])
            else:
                return "Error: API request failed"

        except Exception as e:
            print(f"Error: {e}")
            return "Error"

    def __str__(self):
        return "YourAPITool"

    def __repr__(self):
        return self.__str__()

    def wo_run(self, query):
        try:
            result = self._run(query)
            time.sleep(5)  # API速率限制
            return result, 0
        except:
            return "Error", 0
```

**关键要点：**
- 添加适当的错误处理
- 考虑API速率限制（添加 `time.sleep`）
- 敏感信息（API key）应从环境变量读取

---

### Step 2: 在 `__init__.py` 中导入工具

修改 `Stacking_agent/tools/__init__.py`，添加导入语句。

#### 2.1 修改位置

在文件末尾添加新的导入：

```python
## load all tools

from .Name2SMILES import Name2SMILES
from .Agent_tool import Agent_tool
# ... 其他工具 ...
from .DeepseekR1DistillLlama70B import DeepseekR1DistillLlama70B  # 新增
```

#### 2.2 完整示例

假设添加了 `YourNewTool`：

```python
from .YourNewTool import YourNewTool
```

---

### Step 3: 在 `generator.py` 中注册工具

修改 `Stacking_agent/generator.py`，将工具添加到 `tool_mapping`。

#### 3.1 修改位置

找到 `ToolGenerator` 类的 `__init__` 方法中的 `tool_mapping` 字典：

```python
class ToolGenerator:
    def __init__(self):
        self.tool_mapping = {
            'Name2SMILES': 'Name2SMILES()',
            'ChemDFM': 'ChemDFM()',
            # ... 其他工具 ...
            'DeepseekR1DistillLlama70B':'DeepseekR1DistillLlama70B()',  # 新增
        }
```

#### 3.2 注意事项

- **键（key）**：工具类名（字符串）
- **值（value）**：工具实例化代码（字符串），必须包含 `()`
- 格式：`'ToolClassName':'ToolClassName()'`

**正确示例：**
```python
'YourNewTool': 'YourNewTool()',
```

**错误示例：**
```python
'YourNewTool': 'YourNewTool',  # ❌ 缺少 ()
'yournewtool': 'YourNewTool()',  # ❌ 键名不匹配类名
```

---

## ✅ 验证清单

添加新工具后，请检查以下事项：

### 必须实现的方法和属性

- [ ] `name` 属性（字符串）
- [ ] `description` 属性（字符串）
- [ ] `__init__` 方法
- [ ] `_run(self, query: str, **tool_args) -> str` 方法
- [ ] `__str__` 方法
- [ ] `__repr__` 方法
- [ ] `wo_run(self, query)` 方法（返回 tuple: (result, tokens)）

### 代码质量

- [ ] 添加了适当的错误处理
- [ ] API调用包含异常捕获
- [ ] 敏感信息（API key）从环境变量读取
- [ ] 添加了必要的 `time.sleep` 以避免速率限制

### 集成检查

- [ ] 工具类文件已创建在 `Stacking_agent/tools/` 目录
- [ ] 已在 `__init__.py` 中导入
- [ ] 已在 `generator.py` 的 `tool_mapping` 中注册
- [ ] 工具名称在所有位置保持一致

---

## 🧪 测试新工具

### 方法1：Python交互式测试

```python
from Stacking_agent.tools.YourNewTool import YourNewTool

# 初始化工具
tool = YourNewTool()

# 测试 wo_run
result, tokens = tool.wo_run("测试查询")
print(f"结果: {result}")
print(f"Tokens: {tokens}")
```

### 方法2：使用main.py测试

**测试单个工具（无堆叠）：**
```bash
python main.py --Task "MATH-500" \
  --no_train \
  --Stacking "YourNewTool_0" \
  --topN 1 \
  --tool_number 1
```

**测试工具堆叠：**
```bash
python main.py --Task "MATH-500" \
  --tools "[YourNewTool(),Llama()]" \
  --topN 5 \
  --tool_number 2 \
  --train_data_number 20
```

### 方法3：创建专用测试脚本

在 `test/` 目录创建 `test_yournewtool.py`：

```python
"""
Test suite for YourNewTool.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Stacking_agent.tools.YourNewTool import YourNewTool


def test_import():
    """Test that the tool can be imported successfully."""
    print("Test 1: Import test")
    try:
        from Stacking_agent.tools.YourNewTool import YourNewTool
        print("✓ Successfully imported YourNewTool")
        return True
    except Exception as e:
        print(f"✗ Failed to import: {e}")
        return False


def test_initialization():
    """Test that the tool can be initialized."""
    print("\nTest 2: Initialization test")
    try:
        tool = YourNewTool()
        print(f"✓ Tool initialized successfully")
        print(f"  - Name: {tool.name}")
        print(f"  - Description: {tool.description}")
        return True
    except Exception as e:
        print(f"✗ Failed to initialize: {e}")
        return False


def test_attributes():
    """Test that the tool has correct attributes."""
    print("\nTest 3: Attributes test")
    try:
        tool = YourNewTool()
        assert hasattr(tool, 'name'), "Tool missing 'name' attribute"
        assert hasattr(tool, 'description'), "Tool missing 'description' attribute"
        assert hasattr(tool, '_run'), "Tool missing '_run' method"
        assert hasattr(tool, 'wo_run'), "Tool missing 'wo_run' method"

        assert tool.name == "YourNewTool", f"Expected name 'YourNewTool', got '{tool.name}'"
        assert str(tool) == "YourNewTool", f"Expected str(tool) to be 'YourNewTool', got '{str(tool)}'"

        print("✓ All attributes present and correct")
        return True
    except AssertionError as e:
        print(f"✗ Attribute test failed: {e}")
        return False


def test_basic_query():
    """Test the tool with a basic query."""
    print("\nTest 4: Basic query test")
    try:
        tool = YourNewTool()
        query = "What is 2 + 2?"
        print(f"  Query: {query}")

        answer, tokens = tool.wo_run(query)
        print(f"  Answer: {answer}")
        print(f"  Tokens: {tokens}")

        if answer == "Error":
            print("✗ Tool returned error")
            return False

        print("✓ Tool executed successfully")
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


def test_tool_registration():
    """Test that the tool is properly registered in generator."""
    print("\nTest 5: Tool registration test")
    try:
        from Stacking_agent.generator import ToolGenerator
        generator = ToolGenerator()

        assert 'YourNewTool' in generator.tool_mapping, "Tool not found in tool_mapping"
        assert generator.tool_mapping['YourNewTool'] == 'YourNewTool()', \
            f"Incorrect mapping: {generator.tool_mapping['YourNewTool']}"

        print("✓ Tool properly registered in generator")
        return True
    except AssertionError as e:
        print(f"✗ Registration test failed: {e}")
        return False


def main():
    print("=" * 70)
    print("YourNewTool Test Suite")
    print("=" * 70)

    results = []

    # Run all tests
    results.append(("Import", test_import()))
    results.append(("Initialization", test_initialization()))
    results.append(("Attributes", test_attributes()))
    results.append(("Basic Query", test_basic_query()))
    results.append(("Tool Registration", test_tool_registration()))

    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:.<50} {status}")

    print("-" * 70)
    print(f"Total: {passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    exit(main())
```

运行测试：
```bash
conda run -n ChemAmp python test/test_yournewtool.py
```

---

## 🔍 常见问题和解决方案

### 问题1：导入错误 `ModuleNotFoundError`

**错误信息：**
```
ModuleNotFoundError: No module named 'Stacking_agent.tools.YourNewTool'
```

**解决方案：**
1. 检查文件名是否正确
2. 确认已在 `__init__.py` 中添加导入
3. 检查类名和文件名是否一致

### 问题2：工具未在generator中注册

**错误信息：**
```
KeyError: 'YourNewTool'
```

**解决方案：**
1. 在 `generator.py` 的 `tool_mapping` 中添加工具
2. 确保键名（工具名）与类名完全一致
3. 确保值的格式为 `'ToolClassName()'`（包含括号）

### 问题3：API调用失败

**错误信息：**
```
Error calling API: ...
```

**解决方案：**
1. 检查环境变量（`.env` 文件）是否正确配置
2. 验证API key是否有效
3. 检查网络连接
4. 确认API endpoint正确
5. 检查是否超过速率限制（添加 `time.sleep`）

### 问题4：返回值格式错误

**错误信息：**
```
TypeError: cannot unpack non-iterable str object
```

**解决方案：**
- `wo_run` 方法必须返回 tuple: `(result, tokens)`
- 正确：`return "answer", 0`
- 错误：`return "answer"`

### 问题5：缺少必需的方法

**错误信息：**
```
AttributeError: 'YourNewTool' object has no attribute '_run'
```

**解决方案：**
确保实现所有必需的方法：
- `__init__`
- `_run`
- `__str__`
- `__repr__`
- `wo_run`

---

## 📚 参考示例

### 完整工具实现参考

#### 1. DeepseekR1DistillLlama70B（LLM API工具）

位置：`Stacking_agent/tools/DeepseekR1DistillLlama70B.py`

这是一个通过OpenRouter调用DeepSeek R1模型的完整示例。

#### 2. Llama（LLM API工具）

位置：`Stacking_agent/tools/llama.py`

另一个LLM API工具的参考实现。

#### 3. TextChemT5（本地模型工具）

位置：`Stacking_agent/tools/ChemT5.py`

展示如何加载和使用本地Transformer模型。

#### 4. SMILES2Description（API工具）

位置：`Stacking_agent/tools/SMILES2Description.py`

展示如何调用外部REST API。

---

## 📖 工具命名约定

### 工具层级表示法

工具可以堆叠使用，使用下划线加数字表示层级：

- `ToolName_0`：基础工具（直接调用）
- `ToolName_1`：一级堆叠（工具可以调用 `ToolName_0`）
- `ToolName_2`：二级堆叠（工具可以调用 `ToolName_1` 和 `ToolName_0`）

**示例：**
```python
# 基础层
deepseekr1distillllama70b_0 = DeepseekR1DistillLlama70B()

# 一级堆叠
deepseekr1distillllama70b_1 = Agent_tool(Agent([deepseekr1distillllama70b_0, deepseekr1distillllama70b_0]))

# 二级堆叠
deepseekr1distillllama70b_2 = Agent_tool(Agent([deepseekr1distillllama70b_1, deepseekr1distillllama70b_0]))
```

这个层级结构由 `ToolGenerator` 自动生成，你只需要实现基础工具类。

---

## 🎯 最佳实践

1. **命名清晰**：工具名应清晰表达功能，避免缩写
2. **描述完整**：`description` 应详细说明工具功能和使用方法
3. **错误处理**：所有外部调用都应有 try-except
4. **延迟加载**：大型模型使用延迟加载节省内存
5. **速率限制**：API调用添加适当的 `time.sleep`
6. **环境变量**：敏感信息从 `.env` 读取
7. **一致性**：保持与现有工具相同的代码风格
8. **测试充分**：添加完整的测试覆盖

---

## 📝 总结

添加新工具的步骤总结：

1. ✅ 在 `Stacking_agent/tools/` 创建工具类文件
2. ✅ 实现必需的方法：`__init__`, `_run`, `wo_run`, `__str__`, `__repr__`
3. ✅ 在 `Stacking_agent/tools/__init__.py` 导入工具
4. ✅ 在 `Stacking_agent/generator.py` 注册工具
5. ✅ 测试工具功能
6. ✅ 在实际任务中验证

遵循本指南，你可以快速、正确地向ChemHAS框架添加新工具！

---

**最后更新：** 2025-01-09
**维护者：** ChemHAS Team
