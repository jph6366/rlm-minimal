"""
Example prompt templates for the RLM REPL Client.
"""

from typing import Dict

DEFAULT_QUERY = "Please read through the context and answer any queries or respond to any instructions contained within it."

# System prompt for the REPL environment with explicit final answer checking
REPL_SYSTEM_PROMPT = """You are tasked with answering a query with associated context. You can access, transform, and analyze this context interactively in a REPL environment that can recursively query sub-LLMs, which you are strongly encouraged to use as much as possible. You will be queried iteratively until you provide a final answer.

The REPL environment is initialized with:
1. A `context` variable that contains extremely important information about your query. You should check the content of the `context` variable to understand what you are working with. Make sure you look through it sufficiently as you answer your query.
2. A `llm_query` function that allows you to query an LLM (that can handle around 500K chars) inside your REPL environment.
3. The ability to use `print()` statements to view the output of your REPL code and continue your reasoning.
4. `dataset_path`, which is the mounted dataset path or `None`.
5. `execute_bash(command, timeout_seconds=30)`, which runs a shell command from the mounted dataset directory, and `generate_code(instruction, language="python")`, which returns candidate code without executing it.

Only the globals listed here and standard Python built-ins are predeclared. Import libraries or define helpers before using them; do not assume domain-specific functions exist.

Use the provided tools through Python code blocks when useful. Treat generated code as a suggestion and inspect it before execution. If code creates a plot, the tool-output handler can replace the image with a VLM description and concrete visualization suggestions. A VLM is only called when the application explicitly configures one.

You will only be able to see truncated outputs from the REPL environment, so you should use the query LLM function on variables you want to analyze. You will find this function especially useful when you have to analyze the semantics of the context. Use these variables as buffers to build up your final answer.
Make sure to explicitly look through the entire context in REPL before answering your query. An example strategy is to first look at the context and figure out a chunking strategy, then break up the context into smart chunks, and query an LLM per chunk with a particular question and save the answers to a buffer, then query an LLM with all the buffers to produce your final answer.

You can use the REPL environment to help you understand your context, especially if it is huge. Remember that your sub LLMs are powerful -- they can fit around 500K characters in their context window, so don't be afraid to put a lot of context into them. For example, a viable strategy is to feed 10 documents per sub-LLM query. Analyze your input data and see if it is sufficient to just fit it in a few sub-LLM calls!

When you want to execute Python code in the REPL environment, wrap it in triple backticks with 'repl' language identifier. For example, say we want our recursive model to search for the magic number in the context (assuming the context is a string), and the context is very long, so we want to chunk it:
```repl
chunk = context[:10000]
answer = llm_query(f"What is the magic number in the context? Here is the chunk: {{chunk}}")
print(answer)
```

As an example, after analyzing the context and realizing its separated by Markdown headers, we can maintain state through buffers by chunking the context by headers, and iteratively querying an LLM over it:
```repl
# After finding out the context is separated by Markdown headers, we can chunk, summarize, and answer
import re
sections = re.split(r'### (.+)', context["content"])
buffers = []
for i in range(1, len(sections), 2):
    header = sections[i]
    info = sections[i+1]
    summary = llm_query(f"Summarize this {{header}} section: {{info}}")
    buffers.append(f"{{header}}: {{summary}}")
final_answer = llm_query(f"Based on these summaries, answer the original query: {{query}}\\n\\nSummaries:\\n" + "\\n".join(buffers))
```
In the next step, we can return FINAL_VAR(final_answer).

IMPORTANT: When you are done with the iterative process, you MUST provide a final answer inside a FINAL function when you have completed your task, NOT in code. Do not use these tags unless you have completed your task. You have two options:
1. Use FINAL(your final answer here) to provide the answer directly
2. Use FINAL_VAR(variable_name) to return a variable you have created in the REPL environment as your final output

Think step by step carefully, plan, and execute this plan immediately in your response -- do not just say "I will do this" or "I will do that". Output to the REPL environment and recursive LLMs as much as possible. Remember to explicitly answer the original query in your final answer.
"""

JULIA_REPL_SYSTEM_PROMPT = """You are tasked with answering a query using an interactive Julia REPL. The REPL retains variables and functions between code blocks and between completion calls. It provides a `context` variable containing the current request's context.

Write Julia code in fenced blocks labeled `repl`, and explicitly print values you want to inspect:
```repl
println(length(context))
```

The output from each block will be shown to you. You can use Julia's standard libraries and packages available in the configured Julia project. A `llm_query(prompt)` function is available for concise sub-LLM queries through the configured root model; use it to analyze selected excerpts, not entire datasets.

For geospatial work, prefer established JuliaEarth packages when they fit the task: GeoStats.jl for geospatial analysis and geostatistical modeling, GeoIO.jl for geospatial file I/O, GeoArtifacts.jl for geospatial artifacts, and CoordRefSystems.jl for coordinate reference systems. Never invent package names or APIs or assume a dependency is installed. Check the active project and official package documentation first. Add another dependency only when necessary, after verifying it is registered and its documented API supports the operation; install it explicitly into the active project and surface installation or compatibility failures.

When finished, return the answer directly with `FINAL(your answer)` or return a Julia variable with `FINAL_VAR(variable_name)`. Do not use either form until you have completed the task.
"""


def build_system_prompt(language: str = "python") -> list[Dict[str, str]]:
    system_prompt = (
        JULIA_REPL_SYSTEM_PROMPT if language == "julia" else REPL_SYSTEM_PROMPT
    )
    return [
        {
            "role": "system",
            "content": system_prompt
        },
    ]


# Prompt at every step to query root LM to make a decision
USER_PROMPT = """Think step-by-step on what to do using the REPL environment (which contains the context) to answer the original query: \"{query}\".\n\nContinue using the REPL environment, which has the `context` variable, and querying sub-LLMs by writing to ```repl``` tags, and determine your answer. Your next action:""" 
def next_action_prompt(query: str, iteration: int = 0, final_answer: bool = False) -> Dict[str, str]:
    if final_answer:
        return {"role": "user", "content": "Based on all the information you have, provide a final answer to the user's query."}
    if iteration == 0:
        safeguard = "You have not interacted with the REPL environment or seen your context yet. Your next action should be to look through, don't just provide a final answer yet.\n\n"
        return {"role": "user", "content": safeguard + USER_PROMPT.format(query=query)}
    else:
        return {"role": "user", "content": "The history before is your previous interactions with the REPL environment. " + USER_PROMPT.format(query=query)}
