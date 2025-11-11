from .utils import *
from .tools import *

class Tools:
    def __init__(self, all_tool: list) -> None:
        # Save tool instances for later use
        self.tool_instances = {}
        self.toolConfig = self._tools(all_tool)
        self.initConfig = self._inittools(all_tool)
    def _tools(self, all_tool: list) -> list:
        tool_list = []
        for tool_class in all_tool:
            tool_instance = tool_class
            tool_name = tool_instance.name
            # Store the tool instance for later retrieval
            self.tool_instances[tool_name] = tool_instance
            tool_description = tool_instance.description
            tool_config = function_to_json(tool_instance._run)
            tool_config["tool_name"] = tool_name
            tool_config["tool_description"] = tool_description
            tool_list.append(tool_config)
        return tool_list
    def _inittools(self,all_tool: list) -> list:
        tool_list = []
        for tool_class in all_tool:
            dict = extract_instance_params(tool_class)
            dict['tool_name'] = tool_class.name
            tool_list.append(dict)
        return tool_list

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

            if task_name == 'MATH-500':
                if query.strip().startswith("Solve the following"):
                    return query
                if is_agent:
                    return task_query["query_template_agent"].format(Question=query)
                else:
                    return task_query["query_template_tool"].format(Question=query)

            elif task_name == 'GPQA':
                formatted_query = "What is the correct answer to this question: \n\n" + query
                formatted_query += "\nYour final response should include detailed solution." if is_agent else "\nYou should give step by step reasoning before you answer."
                return formatted_query
            else:
                return query
        except Exception:
            return query

    def __call__(self, tool_name: str,data_index=0,test=False,**tool_args):
        # Check if the tool instance is saved
        if tool_name in self.tool_instances:
            tool_instance = self.tool_instances[tool_name]

            # Auto-format query for MATH-500 and other tasks if needed
            if 'query' in tool_args:
                # Determine if calling an Agent_tool (has 'agent' attribute) or a raw tool
                is_agent = hasattr(tool_instance, 'agent')
                tool_args['query'] = self._format_query_if_needed(tool_args['query'], is_agent)

            # For Agent_tool instances in test mode, use test_run
            if hasattr(tool_instance, 'test_run') and test:
                result, tokens = tool_instance.test_run(**tool_args)
                return result, tokens

            # Otherwise use _run
            return tool_instance._run(**tool_args), 0

        # Fallback to original logic for tools not in instances dict
        for tool in self.toolConfig:
            if tool["tool_name"] == tool_name:
                tool_names = ("Molecule_Design", "Molecule_captioning", "MolecularPropertyPrediction","ReactionPrediction", "MATH-500", "GPQA")
                if any(name in tool_name for name in tool_names):
                    tool_name = 'Agent_tool'
                    tool_args['next_n'] = False
                    tool_args['data_index'] = data_index
                    if test:
                        tool_class = globals()[tool_name]
                        tool_instance = tool_class(**tool_args)
                        result,tokens = tool_instance.test_run(**tool_args)
                        return result,tokens
                tool_class = globals()[tool_name]
                tool_instance = tool_class(**tool_args)
                return tool_instance._run(**tool_args),0
        return "Tool not found, please only input the tool name",0

