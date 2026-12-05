"""
Simple Recursive Language Model (RLM) with REPL environment.
"""

from typing import Dict, List, Optional, Any 
from pathlib import Path

from rlm import RLM
from rlm.repl import PythonSession
from rlm.session import REPLSession
from rlm.tool_output import ToolOutputHandler
from rlm.utils.llm import OpenAIClient
from rlm.utils.prompts import DEFAULT_QUERY, next_action_prompt, build_system_prompt
import rlm.utils.utils as utils

from rlm.logger.root_logger import ColorfulLogger
from rlm.logger.repl_logger import REPLEnvLogger


class RLM_REPL(RLM):
    """
    LLM Client that can handle long contexts by recursively calling itself.
    """
    
    def __init__(self, 
                 api_key: Optional[str] = None, 
                 model: str = "gpt-5",
                 recursive_model: str = "gpt-5",
                 max_iterations: int = 20,
                 depth: int = 0,
                 enable_logging: bool = False,
                 repl_session: Optional[REPLSession] = None,
                 dataset_path: str | Path | None = None,
                 tool_output_handler: Optional[ToolOutputHandler] = None,
                 ):
        self.api_key = api_key
        self.model = model
        self.recursive_model = recursive_model
        self.llm = OpenAIClient(api_key, model) # Replace with other client
        
        # Track recursive call depth to prevent infinite loops
        self.repl_env = repl_session
        self.dataset_path = dataset_path
        if dataset_path is not None and repl_session is not None:
            raise ValueError(
                "dataset_path is supported when RLM_REPL creates its Python session; "
                "configure a supplied session directly."
            )
        if self.repl_env is not None:
            self.repl_env.set_llm_query(self._query_sub_rlm)
        self.tool_output_handler = (
            tool_output_handler if tool_output_handler is not None else ToolOutputHandler()
        )
        self._closed = False
        self.depth = depth # Unused in this version.
        self._max_iterations = max_iterations
        
        # Initialize colorful logger
        self.logger = ColorfulLogger(enabled=enable_logging)
        self.repl_env_logger = REPLEnvLogger(enabled=enable_logging)
        
        self.messages = [] # Initialize messages list
        self.query = None
    
    def _query_sub_rlm(self, prompt: str) -> str:
        if not isinstance(prompt, str):
            raise TypeError("llm_query prompt must be a string")
        return self.llm.completion([{"role": "user", "content": prompt}])

    def setup_context(self, context: List[str] | str | List[Dict[str, str]], query: Optional[str] = None):
        """
        Setup the context for the RLMClient.

        Args:
            context: The large context to analyze in the form of a list of messages, string, or Dict
            query: The user's question
        """
        if query is None:
            query = DEFAULT_QUERY

        if self._closed:
            raise RuntimeError("RLM session is closed")
        self.query = query
        self.logger.log_query_start(query)

        context_data, context_str = utils.convert_context_for_repl(context)
        if self.repl_env is None:
            self.repl_env = PythonSession(
                recursive_model=self.recursive_model,
                dataset_path=self.dataset_path,
            )
            self.repl_env.set_llm_query(self._query_sub_rlm)
        self.repl_env.set_context(context_data, context_str)

        self.messages = build_system_prompt(
            language=getattr(self.repl_env, "language", "python")
        )
        self.logger.log_initial_messages(self.messages)
        
        return self.messages

    def completion(self, context: List[str] | str | List[Dict[str, str]], query: Optional[str] = None) -> str:
        """
        Given a query and a (potentially long) context, recursively call the LM
        to explore the context and provide an answer using a REPL environment.
        """
        query = query or DEFAULT_QUERY
        self.messages = self.setup_context(context, query)
        
        # Main loop runs for fixed # of root LM iterations
        for iteration in range(self._max_iterations):
            
            # Query root LM to interact with REPL environment
            response = self.llm.completion(self.messages + [next_action_prompt(query, iteration)])
            
            # Check for code blocks
            code_blocks = utils.find_code_blocks(response)
            self.logger.log_model_response(response, has_tool_calls=code_blocks is not None)
            
            # Process code execution or add assistant message
            if code_blocks is not None:
                self.messages = utils.process_code_execution(
                    response, self.messages, self.repl_env, 
                    self.repl_env_logger, self.logger, self.tool_output_handler
                )
            else:
                # Add assistant message when there are no code blocks
                assistant_message = {"role": "assistant", "content": "You responded with:\n" + response}
                self.messages.append(assistant_message)
            
            # Check that model produced a final answer
            final_answer = utils.check_for_final_answer(
                response, self.repl_env, self.logger,
            )

            # In practice, you may need some guardrails here.
            if final_answer:
                self.logger.log_final_response(final_answer)
                return final_answer

            
        # If we reach here, no final answer was found in any iteration
        print("No final answer found in any iteration")
        self.messages.append(next_action_prompt(query, iteration, final_answer=True))
        final_answer = self.llm.completion(self.messages)
        self.logger.log_final_response(final_answer)

        return final_answer
    
    def cost_summary(self) -> Dict[str, Any]:
        """Get the cost summary of the Root LM + Sub-RLM Calls."""
        raise NotImplementedError("Cost tracking not implemented for RLM REPL.")

    def reset(self):
        """Reset the (REPL) environment and message history."""
        if self._closed:
            raise RuntimeError("RLM session is closed")
        if self.repl_env is not None:
            self.repl_env.reset()
            self.repl_env.set_llm_query(self._query_sub_rlm)
        self.messages = []
        self.query = None

    def close(self):
        """Close the persistent REPL session and release its resources."""
        if self._closed:
            return
        if self.repl_env is not None:
            self.repl_env.close()
            self.repl_env = None
        self.messages = []
        self.query = None
        self._closed = True


if __name__ == "__main__":
    pass
